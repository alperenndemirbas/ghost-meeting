# Lost item test set

Written on 2026-12-25, before any measurement.

## Setup

- The phone is the room camera. It is fixed in place and does not move between a reference and its shots.
- Only a zone is checked: the table, its chairs and the floor right around them. The zone is a per-room setting.
- The zone holds no personal items when the reference is taken.
- No people in any shot.
- Live, the reference is taken automatically while the room is empty, just before the meeting.

## Shots (30 + reference)

`R1`: empty zone, normal light. Take it again whenever the phone moves.

| ID | Large item | Where |
|---|---|---|
| L01 | backpack | on a chair |
| L02 | backpack | on the floor by the table |
| L03 | backpack | on the table |
| L04 | jacket | over a chair back |
| L05 | jacket | on a chair seat |
| L06 | dark jacket | on a dark chair |
| L07 | laptop, closed | on the table |
| L08 | laptop, open | on the table |
| L09 | umbrella | on the table |
| L10 | umbrella | on the floor |
| L11 | notebook or book | on the table |
| L12 | water bottle or thermos | on the table |

| ID | Small item | Where |
|---|---|---|
| S01 | phone | on the table |
| S02 | phone | on a chair |
| S03 | keys | on the table |
| S04 | glasses | on the table |
| S05 | charger with cable | on the table |
| S06 | wallet or earphone case | on the table |

| ID | No item, but the scene may differ |
|---|---|
| N01 | nothing changed |
| N02 | nothing changed, a few minutes later |
| N03 | one chair pulled out |
| N04 | all chairs moved |
| N05 | one chair turned around |
| N06 | table pushed a little |
| N07 | room light in the other state (on/off) |
| N08 | curtain in the other state (open/closed) |
| N09 | room door or fridge door open (outside the zone) |
| N10 | jacket added outside the zone |
| N11 | empty paper cup on the table |
| N12 | crumpled tissue on the table |

Rubbish (N11, N12) does not count as a lost item.

## Success criteria

| Measure | Target |
|---|---|
| Large items found | at least 90% (11 of 12) |
| False alarms on N shots | at most 10% (1 of 12) |
| Small items found | reported separately, no target |
| Correct item name | reported separately, no target |

Time per image, VRAM and RAM are also reported.

The set is small and comes from one room, so passing shows that the approach works here, not in general.
Prompts must not be tuned on these shots; use other photos for that.
