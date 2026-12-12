"""LLM agent data collection, direction 1A: Claude takes the human operator's place on the same controls.

The arm through six SpaceMouse numbers that go through the human's mapping
program, number keys 1-9 for the same approach planner, the Shadow hand's 18
finger motors (all free; the two wrist actuators stay at 0). Each turn the
model gets three views (v2: the human window's main view plus a top and a
side view around the hand, to scale) and the scene in numbers.

Modules:
  claude_cli    one conversation with Claude through the Claude Code CLI (the user's own login), images included
  spacemouse    six numbers -> the human SpaceMouse mapper (dead zone, smoothing, coupling, snap, scale, clamp)
  planner_keys  number keys -> the human entry's approach planner (OMPL sidecar or straight lines)
  hand          the 18 finger motors: ranges, signs, steady motion at a capped speed
  views         the three images for the model: the window's main view + the agent views
  agent_views   the top and side views (orthographic, 1 cm grid, outlines, fingertip dots)
  scene         the scene as numbers (snapshot) and as the text the model reads (with the object under the hand)
  commands      the model's JSON reply -> checked commands (spacemouse / key / done)
  executor      one command -> control ticks, in the human loop's order
  prompt        the system prompt (operator's manual) and the per-turn messages
  scripted      a rule-based stand-in for the model (offline tests, no tokens)
  recorder      the human entry's demo recorder with a third arm owner, "agent"
  episode       the collection loop (window, CSV, demos, videos)
"""
