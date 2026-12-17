# RTK hooks for Claude Code

Generate the three files locally from the pinned RTK 0.51.0 binary. Run this from the repository root in a fresh shell after placing the expected Linux binary at `tools/rtk-0.51.0`. The isolated temporary home keeps your existing Claude Code settings untouched.

```sh
set -eu
binary="$PWD/tools/rtk-0.51.0"
printf '%s  %s\n' b947215511bfd8f5f6eb12c6b6d4a9f70b72e9ce37442cfa4df2352b033cd0ea "$binary" | sha256sum -c -
tmp=$(mktemp -d)
env -i HOME="$tmp" PATH="$PATH" RTK_TELEMETRY_DISABLED=1 "$binary" init -g
cp "$tmp/.claude/RTK.md" "$tmp/.claude/CLAUDE.md" "$tmp/.claude/settings.json" methods/vendor/rtk-claude/
```

The runner verifies all three hashes and the binary before each run. See `RtkMethod` in `efficiency_bench/native_claude.py` for the expected values. The empty user filter template is unused.
