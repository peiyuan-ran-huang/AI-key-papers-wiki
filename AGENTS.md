# For Codex and other agents

The skills here were tried by AI sessions with Claude Code. Following them in Codex or another program is untested, so tell the reader when a step does not work as written.

Read [CLAUDE.md](CLAUDE.md) in full before you do anything here: its rules bind you too.

When the reader types `/query`, `/intake`, `/ingest`, `/audit`, `/cross-verify`, `/lint` or `/erase` (or asks for that task in other words), open `.claude/skills/<name>/SKILL.md` and follow it. If your program keeps `/` for its own commands, the reader can write "do the intake skill for ..." instead. `$ARGUMENTS` in a skill stands for what the reader typed after its name. Where a skill speaks of a subagent, use a fresh agent or a fresh session that has not seen your work. Where it says `claude(<model>)`, name the maker and model that you really are, for example `codex(<model>)`.
