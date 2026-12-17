"""Isolated Docker task environments. Host credentials never enter the agent."""

import json
from pathlib import Path
import shlex
import subprocess
import time
import uuid

from .artifacts import save
from .harbor_tasks import HARBOR_SOURCES, memory_mb


def command(args, timeout=1200):
    return subprocess.run(args, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                          timeout=timeout, check=True).stdout.decode('utf-8')


class Sandbox:
    def __init__(self, image, workspace, cpus, memory_mb, log_dir, network='none',pids_limit=2048,mounts=None,
                 snapshot_policy=None,_handoff_command=None):
        from .snapshot_handoff import load_policy
        self._snapshot_policy=load_policy(snapshot_policy)
        self._snapshot_preserve=False
        self.name = 'efficiency-' + uuid.uuid4().hex[:16]
        self.workspace, self.log_dir = workspace, Path(log_dir)
        self.cpus,self.memory_mb=cpus,memory_mb
        self.pids_limit=pids_limit
        self._grading = network=='bridge'
        self._temporary_images=[]
        self.log_dir.mkdir(parents=True, exist_ok=True)
        args = ['docker','run','--detach','--name',self.name,'--network',network,
                '--cpus',str(cpus),'--memory',str(memory_mb)+'m','--memory-swap',str(memory_mb)+'m',
                '--pids-limit',str(pids_limit),'--security-opt','no-new-privileges',
                '--entrypoint','/bin/bash']
        for source,target,readonly in mounts or []:
            args += ['--mount','type=bind,source='+str(source)+',target='+target+(',readonly' if readonly else '')]
        args += [image,'-c','sleep infinity']
        if _handoff_command is None:
            command(args)
            self._container_metadata=json.loads(command(['docker','inspect',self.name]))
        else:
            _handoff_command(args,timeout=1200)
            self._container_metadata=json.loads(_handoff_command(['docker','inspect',self.name],timeout=1200))
        save(self.log_dir/'container.json', self._container_metadata)

    def execute(self, script, prefix, timeout=180, env=None):
        prefix = Path(prefix)
        prefix.parent.mkdir(parents=True, exist_ok=True)
        start = time.monotonic()
        # timeout terminates the actual in-container process group, not only the
        # local Docker client. Non-login shell preserves image-configured PATH.
        wrapped = 'timeout -k 5 ' + str(max(1,int(timeout))) + 's /bin/bash -c ' + shlex.quote(script)
        # env holds only non-secret values (a verifier's placeholder key and relay address).
        variables = [part for name, value in sorted((env or {}).items()) for part in ('--env', name+'='+value)]
        with prefix.with_suffix('.stdout.bin').open('wb') as out, prefix.with_suffix('.stderr.bin').open('wb') as err:
            proc = subprocess.Popen(['docker','exec','--workdir',self.workspace]+variables+[self.name,
                                     '/bin/bash','-c',wrapped],stdout=out,stderr=err)
            try:
                code = proc.wait(timeout=timeout+20)
            except subprocess.TimeoutExpired:
                command(['docker','kill',self.name],timeout=30)
                proc.kill()
                proc.wait()
                code = 124
        result = {"exit_code": code,
                  "stdout": prefix.with_suffix('.stdout.bin').read_bytes().decode('utf-8',errors='replace'),
                  "stderr": prefix.with_suffix('.stderr.bin').read_bytes().decode('utf-8',errors='replace'),
                  "wall_seconds": time.monotonic()-start}
        save(prefix.with_suffix('.json'), result)
        return result

    def upload(self, source, destination):
        command(['docker','cp',str(source),self.name+':'+destination])

    def download(self, source, destination):
        Path(destination).parent.mkdir(parents=True, exist_ok=True)
        command(['docker','cp',self.name+':'+source,str(destination)])

    def grading_network(self):
        # Grader dependencies may need registries. The model has stopped and
        # cannot execute commands after this point.
        if self._grading:
            return
        if self._snapshot_policy is not None:
            from .snapshot_handoff import SnapshotHandoff
            # Failure must not let the caller's finally block delete its only
            # complete filesystem. Legacy callers retain their original path.
            self._snapshot_preserve=True
            handoff=None
            try:
                if len(self._container_metadata)!=1:
                    raise RuntimeError('Snapshot source container metadata is incomplete')
                handoff=SnapshotHandoff(self._snapshot_policy,self._container_metadata[0],self.log_dir)
                def create_grader(image,host_command):
                    return Sandbox(image,self.workspace,self.cpus,self.memory_mb,self.log_dir/'grader',
                                   network='bridge',pids_limit=self.pids_limit,
                                   snapshot_policy=self._snapshot_policy,_handoff_command=host_command)
                replacement=handoff.perform(create_grader)
                self._temporary_images.append(handoff.image_id)
                self.name=replacement.name
                self._container_metadata=replacement._container_metadata
                self._grading=True
                self._snapshot_preserve=False
                return
            except BaseException:
                if handoff is not None and handoff.image_id is not None:
                    self._temporary_images.append(handoff.image_id)
                raise
        # Docker refuses attaching a bridge to a container created in "none"
        # mode. Commit the exact filesystem and start a separate grader runtime.
        # The agent's process tree is destroyed; only its filesystem survives.
        image=command(['docker','commit',self.name]).strip()
        self._temporary_images.append(image)
        replacement=Sandbox(image,self.workspace,self.cpus,self.memory_mb,self.log_dir/'grader',
                            network='bridge',pids_limit=self.pids_limit)
        subprocess.run(['docker','rm','--force',self.name],check=True,stdout=subprocess.DEVNULL)
        self.name=replacement.name
        self._grading=True

    def patch(self, destination, base):
        # Include newly created files and all committed edits relative to the
        # initial image commit. Never allow an agent-created commit to hide edits.
        result = self.execute('git add -A && git diff --cached '+shlex.quote(base),
                              Path(destination).with_suffix('.capture'), timeout=120)
        if result['exit_code']:
            raise RuntimeError('Failed to capture candidate patch')
        Path(destination).write_text(result['stdout'])

    def stop(self):
        if self._snapshot_preserve:
            save(self.log_dir/'snapshot-handoff-preserved.json',{'container':self.name,
                 'images':self._temporary_images,'cleanup_withheld':True,
                 'reason':'Opt-in snapshot handoff unresolved; preserve exact filesystem for audited recovery'})
            return
        subprocess.run(['docker','rm','--force',self.name],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
        for image in self._temporary_images:
            subprocess.run(['docker','image','rm',image],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)


def prepare_image(task, data_root, logs):
    logs = Path(logs)
    logs.mkdir(parents=True, exist_ok=True)
    if task['source'] == 'swe-bench':
        row = json.loads((Path(data_root)/'swe-rows.json').read_text())[task['upstream_id']]
        image = row['image']
        build_args = ['docker','pull',image]
        workspace, cpus, memory = '/testbed',4,8192
    else:
        import tomllib
        root = task_directory(task, data_root)
        cfg = tomllib.loads((root/'task.toml').read_text())
        env = cfg['environment']
        image = 'efficiency-task-' + task['upstream_id'] + ':v1'
        build_args = ['docker','build','--tag',image,str(root/'environment')]
        if task.get('repository') in ('simple-login_app','secdev_scapy'):
            # These published images put a verifier utility venv before the
            # project's global Python. SimpleLogin needs its installed pytest;
            # historical Scapy's vendored six imports fail on utility Python
            # 3.12 but work on the image's project Python 3.8.
            # Select that interpreter for both agents and graders, without
            # changing source or installing different dependencies.
            derived=logs/'environment.Dockerfile'
            derived.write_text((root/'environment/Dockerfile').read_text()+'\nENV PATH=/usr/local/bin:${PATH}\n')
            build_args=['docker','build','--file',str(derived),'--tag',image,str(root/'environment')]
        workspace = atlas_workspace(json.loads((root/'tests/config.json').read_text())) if task['source']=='swe-atlas' else None
        cpus, memory = env.get('cpus',1),memory_mb(env)
    with (logs/'build.stdout').open('wb') as out, (logs/'build.stderr').open('wb') as err:
        subprocess.run(build_args,stdout=out,stderr=err,check=True,timeout=1800)
    metadata = json.loads(command(['docker','image','inspect',image]))[0]
    if metadata['Architecture'] != 'amd64':
        raise RuntimeError('Suite requires a native x86_64 worker')
    # Immutable image ID is used for execution after the first preparation.
    save(logs/'image.json',metadata)
    workspace = workspace or metadata['Config'].get('WorkingDir') or '/app'
    # k6's parallel Chromium fixtures exceeded 2,048 tasks (threads included),
    # with cgroup pids.events proving failed process creation. Keep the same
    # bounded allowance for the agent and its separate grading runtime.
    pids_limit=8192 if task.get('repository')=='grafana_k6' else 2048
    if task.get('upstream_id')=='task-696719205599a51110d4b435':
        # This task runs the wider browser suite. Its native gold control hit
        # 8,192 threads; the native gold diagnostic peaked at 9,737 with this
        # allowance and removed four extra regressions and 906 missing cases.
        pids_limit=32768
    return {"image": metadata['Id'], "workspace": workspace, "cpus": cpus,
            "memory_mb": memory,"pids_limit":pids_limit}


def task_directory(task, data_root):
    if task['source'] == 'terminal-bench' or task['source'] in HARBOR_SOURCES:
        return Path(data_root)/task['source']/task['upstream_id']
    return Path(data_root)/'swe-atlas/data/rf'/task['upstream_id']


def atlas_workspace(config):
    path=config.get('mount_path')
    if not isinstance(path,str) or not path.startswith('/') or path=='/' or '..' in Path(path).parts:
        raise ValueError('Atlas task must declare an absolute project mount_path')
    return path
