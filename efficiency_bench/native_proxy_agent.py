"""Opt-in isolated proxy lifecycle around the unchanged stock NativeAgent.

This module does not supply a Linux process launcher or admit a paid arm. The
controller must supply a separately reviewed, SHA-bound isolated factory. A
per-trial adapter keeps one proxy/scorer across session tickets, then exports
its drained artifacts before removing its own resources.
"""

import inspect
import json
from pathlib import Path
import platform
import threading

from .artifacts import inventory, save
from .campaign_admission import verify_artifact_inventory
from .native_agent import NativeAgent
from . import native_agent, native_proxy
from .native_proxy import ProxyGatewayAdapter, ProxyGuardError, ProxyRuntime, sha_file
from .providers import OPENAI_MODELS, SOL


STOCK_NATIVE_AGENT_SHA256 = '14628606ff173ec1f0881a74cf95d283048dbd875785405830ef0938bcea6286'
FACTORY_SCHEMA = 'isolated-native-proxy-factory/v1'
MANIFEST_SCHEMA = 'isolated-native-proxy-runtime/v1'
SOURCE_ROLES = frozenset(('factory', 'launcher', 'worker', 'linux_host',
                          'native_proxy', 'native_agent', 'native_proxy_agent'))


def _require(value, reason):
    if not value:
        raise ProxyGuardError(reason)


def _source_file(factory):
    target = factory if inspect.isfunction(factory) else type(factory)
    location = inspect.getsourcefile(target)
    _require(location is not None, 'An isolated factory requires reviewable Python source')
    return Path(location).resolve()


def _unresolved(ledger, owner):
    with ledger.transaction() as db:
        return db.execute("SELECT id,state FROM calls WHERE owner=? AND state IN "
                          "('pending','unknown','overrun')", (owner,)).fetchall()


class _OwnedMethod:
    """Adapt the public stop seam to drain -> stable export -> own cleanup.

The isolated implementation's prepare_stop(ledger) must pause dispatch and
finish its worker only after a protected host drain acknowledgement. It leaves
the lease and files in place. stop() then removes only that drained lease.
Neither operation may replay a provider request or discard unresolved charges.
"""
    def __init__(self, process, gateway, owner, directory, manifest_sha256):
        self.process, self.gateway, self.owner = process, gateway, owner
        self.directory, self.manifest_sha256 = Path(directory), manifest_sha256
        self.drained = self.exported = self.closed = False
        for name in ('start', 'guard', 'prepare_stop', 'export_raw_artifacts', 'stop'):
            _require(callable(getattr(process, name, None)),
                     'Isolated method lacks reviewed lifecycle: ' + name)

    @property
    def url(self):
        return self.process.url

    def start(self):
        self.process.start()

    def guard(self):
        return self.process.guard()

    def stop(self):
        if self.closed:
            return
        _require(not _unresolved(self.gateway.ledger, self.owner),
                 'Unresolved owner charges retained; no isolated method cleanup')
        if not self.drained:
            proof = self.process.prepare_stop(self.gateway.ledger)
            _require(isinstance(proof, dict) and proof.get('owner') == self.owner
                     and proof.get('active_native_requests') == 0
                     and proof.get('unresolved_owner_rows') == 0
                     and proof.get('production_manifest_sha256') == self.manifest_sha256,
                     'Missing exact-owner protected isolated drain proof')
            save(self.directory / 'isolated-drain.json', proof)
            self.drained = True
        if not self.exported:
            destination = self.directory / 'isolated-runtime'
            result = self.process.export_raw_artifacts(destination)
            _require(isinstance(result, dict), 'Isolated exporter omitted its raw artifact inventory')
            location = Path(result.get('artifact_inventory_path', ''))
            _require(location.is_absolute() and destination.resolve() in location.resolve().parents,
                     'Isolated artifact inventory must remain in its trial export')
            verified = verify_artifact_inventory(location, result.get('artifact_inventory_sha256'))
            save(self.directory / 'isolated-export.json', dict(owner=self.owner,
                 production_manifest_sha256=self.manifest_sha256, verified_artifacts=verified,
                 export_before_namespace_cleanup=True))
            self.exported = True
        # Recheck accounting after copying; an export must not admit background
        # calls. The method's own stop guard also checks its private hop/lease.
        _require(not _unresolved(self.gateway.ledger, self.owner),
                 'Owner exposure appeared during export; resources retained')
        self.process.stop()
        self.closed = True


class NativeProxyAgent(NativeAgent):
    """Stock native coding loop with only its registered transport substituted."""
    def __init__(self, model, gateway, owner, cap, directory, runtime,
                 gemini_aliases, method=None, *, proxy_gateway, proxy_manifest, workday=None):
        _require(model in OPENAI_MODELS and method == proxy_manifest,
                 'Proxy factory requires its exact admitted Sol method manifest')
        self.proxy_manifest = dict(proxy_manifest)
        self.proxy_gateway = proxy_gateway
        # Inherited method remains None: no hook, prompt, skill or launch edits.
        super().__init__(model, proxy_gateway, owner, cap, directory, runtime,
                         gemini_aliases, method=None, workday=workday)


class ProxyAgentFactory:
    """Controller-owned factory/finalizer; absent an isolated factory, refuse.

The supplied callable has protocol_schema=FACTORY_SCHEMA and signature
    (runtime, directory, upstream, *, adapter, owner) -> isolated method.
It must allocate fresh UID/HOME/scorer state and atomic concurrent lease slots.
No default MethodProcess, diagnostic Candidate runtime or private mock launcher
is accepted. Actual Linux proof creation and ready flags are outside this module.
"""
    def __init__(self, runtime, isolated_factory, manifest_path, manifest_sha256,
                 method, *, _adapter_class=ProxyGatewayAdapter):
        _require(type(runtime) is ProxyRuntime, 'Only the strict production ProxyRuntime is accepted')
        _require(isolated_factory is not native_proxy.MethodProcess
                 and callable(isolated_factory)
                 and getattr(isolated_factory, 'protocol_schema', None) == FACTORY_SCHEMA,
                 'An explicit reviewed isolated Linux factory is required')
        self.runtime, self.isolated_factory = runtime, isolated_factory
        self.manifest_path, self.manifest_sha256 = Path(manifest_path), manifest_sha256
        self.method, self.adapter_class = dict(method), _adapter_class
        self.lock, self.contexts = threading.RLock(), {}
        self.manifest = self.validate_sources()
        _, _, admission = runtime.validate()
        _require(admission.get('production_runtime_manifest_sha256') == manifest_sha256
                 and admission.get('production_factory_schema') == FACTORY_SCHEMA,
                 'Linux admission does not bind the isolated production runtime')

    def validate_sources(self):
        _require(platform.system() == 'Linux', 'Production proxy agent requires Linux')
        path = self.manifest_path
        _require(path.is_absolute() and path.is_file() and not path.is_symlink()
                 and path.resolve() == path and sha_file(path) == self.manifest_sha256,
                 'Production proxy runtime manifest changed or is not retained')
        manifest = json.loads(path.read_bytes())
        expected = dict(schema=MANIFEST_SCHEMA, method=self.runtime.method,
                        model=SOL, codex_version='0.162.0', node_version='22.20.0',
                        isolated_linux_factory=True, max_live_trials=4,
                        scorer_threads=4, fresh_uid_home_per_trial=True,
                        compression_off=self.runtime.compression_off,
                        one_process_across_session_tickets=True,
                        drain_export_before_cleanup=True)
        _require(all(manifest.get(key) == value for key, value in expected.items()),
                 'Missing or mismatched isolated production policy')
        _require(self.method.get('id') == self.runtime.method
                 and self.method.get('type') == 'api-proxy'
                 and (self.method.get('version'), self.method.get('commit'))
                     == native_proxy.SOURCE_PINS[self.runtime.method]
                 and self.method.get('compression_off', False) == self.runtime.compression_off
                 and self.method.get('production_manifest_sha256') == self.manifest_sha256,
                 'Method definition does not bind its production manifest')
        pins = manifest.get('runtime_pins', {})
        for field in ('python_sha256', 'dependency_freeze_sha256', 'model_manifest_sha256',
                      'source_proof_sha256', 'headroom_core_sha256'):
            _require(pins.get(field) == getattr(self.runtime, field),
                     'Production manifest runtime pin changed: ' + field)
        files = manifest.get('source_files')
        _require(isinstance(files, list) and len(files) == len(SOURCE_ROLES),
                 'All isolated runtime source roles must be pinned')
        observed = {}
        for row in files:
            _require(isinstance(row, dict) and row.get('role') in SOURCE_ROLES
                     and row['role'] not in observed, 'Unknown or duplicate runtime source role')
            source = Path(row.get('path', ''))
            _require(source.is_absolute() and source.is_file() and not source.is_symlink()
                     and source.resolve() == source and sha_file(source) == row.get('sha256'),
                     'Isolated source bytes changed: ' + row['role'])
            observed[row['role']] = source
        _require(observed['factory'] == _source_file(self.isolated_factory)
                 and observed['native_proxy'] == Path(native_proxy.__file__).resolve()
                 and observed['native_agent'] == Path(native_agent.__file__).resolve()
                 and observed['native_proxy_agent'] == Path(__file__).resolve()
                 and sha_file(observed['native_agent']) == STOCK_NATIVE_AGENT_SHA256,
                 'Factory/protocol/stock native source identity changed')
        return manifest

    def __call__(self, model, gateway, owner, cap, directory, runtime,
                 gemini_aliases, method=None):
        self.validate_sources()
        _require(model in OPENAI_MODELS and method == self.method,
                 'Proxy trial model or admitted method changed')
        key = (owner, str(Path(directory).resolve()))
        with self.lock:
            _require(not any(prior[0] == owner or prior[1] == key[1]
                             for prior in self.contexts),
                     'Existing proxy owner or trial directory cannot be replayed')
            context = dict(adapter=None, finalized=False, directory=Path(directory), owner=owner)
            self.contexts[key] = context
        # The factory closure is called only by register(), after adapter has
        # been assigned and before the registered owner is allowed to dispatch.
        def isolated(runtime, method_directory, upstream):
            process = self.isolated_factory(runtime, method_directory, upstream,
                adapter=context['adapter'], owner=owner)
            return _OwnedMethod(process, gateway, owner, method_directory, self.manifest_sha256)
        adapter = self.adapter_class(gateway, self.runtime, close_gateway=False,
                                     _runtime_factory=isolated)
        context['adapter'] = adapter
        return NativeProxyAgent(model, gateway, owner, cap, directory, runtime,
            gemini_aliases, method=method, proxy_gateway=adapter, proxy_manifest=self.method)

    def finalize(self, agent, *, owner, directory):
        """Works even when NativeAgent construction failed after owner startup."""
        key = (owner, str(Path(directory).resolve()))
        with self.lock:
            context = self.contexts.get(key)
        if context is None:
            # Source validation can fail before any adapter/lease is created.
            return
        if context['finalized']:
            return
        adapter = context['adapter']
        try:
            if adapter is not None:
                adapter.close()
            save(Path(directory) / 'proxy-finalizer.json', dict(owner=owner,
                 drained=True, adapter_created=adapter is not None,
                 shared_gateway_closed=False, provider_requests_not_replayed=True))
            context['finalized'] = True
        except BaseException as exc:
            save(Path(directory) / 'proxy-finalizer-error.json', dict(owner=owner,
                 error_type=type(exc).__name__, resources_and_exposure_retained=True,
                 provider_requests_not_replayed=True))
            raise
        finally:
            inventory(directory)
