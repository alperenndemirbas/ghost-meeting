# Labeling rules for the person-detection test set

Written **before** looking at any model output, so the ground truth does not
drift toward what a model happens to detect.

## Scope
- Source: two videos of one room (`room_bright`, `room_dim`), sampled at 1 frame per second.
- All people in the videos gave consent. Frames stay local (`data/`, not in git).

## Rules
1. **One class:** `person`.
2. **Visible extent:** the box covers only the visible part of the person,
   not the part we guess is hidden (same convention as COCO, which the models were trained on).
3. **Label if the head or part of the torso is visible**, including a head
   close to the camera. **Do not label** if only a hand, arm or foot is visible.
4. **One box per person**, also when people overlap.
5. **Not a person:** empty clothes, jackets hanging on chairs, reflections, photos.
6. **When in doubt:** if you cannot say "this is a person" with the frame zoomed in, do not label.
7. **People beyond the door** (in the corridor) are labeled like anyone else.
   No separate "outside the room" tag: in a meeting room the door is normally
   closed, and a passer-by is seen only briefly, which the 3 s debounce and the
   dwell time already filter out.

## Notes
- The "dark" video is only slightly dimmer than the bright one; results are
  reported as *bright* vs *dim*, not as a real low-light test.
- The live stream (Larix free tier) has a large "TEST STREAM" watermark that
  these videos do not have.
