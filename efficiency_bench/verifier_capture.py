"""Keep native Go test streams that the upstream verifier deletes."""

from pathlib import Path


RM_CAPTURE = r'''#!/bin/bash
# Preserve Go's full JSON stream before native verifier cleanup, then perform
# the requested deletion with the original utility and its original arguments.
capture_only=0
if [ "${1:-}" = '--capture-only' ]; then
    capture_only=1
    shift
fi
for candidate in "$@"; do
    case "$candidate" in
        /tmp/*)
            if [ -f "$candidate" ] && head -c 2048 "$candidate" | grep -q '"Action"'; then
                mkdir -p /logs/verifier/raw-tests
                # BusyBox requires templates to end in XXXXXX. A retained
                # directory also prevents a later capture reusing the filename.
                stream_dir=$(mktemp -d /logs/verifier/raw-tests/go-XXXXXX)
                destination="$stream_dir/stream.ndjson"
                if [ -z "$stream_dir" ] || ! cp -- "$candidate" "$destination"; then
                    printf '%s\n' 'Unable to preserve native Go test stream' >> /logs/verifier/capture-error.txt
                else
                    printf '%s\t%s\t%s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$candidate" "$destination" >> /logs/verifier/raw-tests/capture-index.tsv
                fi
            fi
            ;;
    esac
done
[ "$capture_only" -eq 1 ] && exit 0
exec /bin/rm "$@"
'''


def install_capture(sandbox, directory):
    script=Path(directory)/'capture-rm.sh'
    script.write_text(RM_CAPTURE)
    sandbox.upload(script,'/efficiency-capture-rm.sh')
    result=sandbox.execute('mkdir -p /efficiency-verifier-tools && '
        'cp /efficiency-capture-rm.sh /efficiency-verifier-tools/rm && '
        'chmod 755 /efficiency-verifier-tools/rm',Path(directory)/'install-capture')
    if result['exit_code']:
        raise RuntimeError('Unable to install native verifier stream capture')
