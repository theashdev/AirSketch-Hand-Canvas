# Advanced Hand Tracking Drawing

Draw on a black screen with your index finger. Your camera preview stays in the top-right corner, and shaking an open hand clears the drawing.

## Run

```powershell
py hand_draw.py
```

Or double-click:

```text
run_hand_draw.bat
```

## Gestures

- Draw: hold up only your index finger and move it.
- Pause: open more fingers, make a pinch, or move your hand out of frame.
- Erase everything: open your hand and shake it left-right quickly.
- Quit: press `q` or `Esc`.
- Manual clear: press `c`.

## Notes

If the wrong camera opens, change `CAMERA_INDEX = 0` near the top of `hand_draw.py` to `1` or `2`.
