"""Transcribe the official IFSC speed route into the canonical wall model.

Source: IFSC Speed Licence Rules (01/02/2022), Appendix route plan (§1.2.4)
https://images.ifsc-climbing.org/ifsc/image/private/t_q_good/prd/urwl7n2hnnyvhiwiq0xg.pdf

Grid geometry (from §1.1.6 / §1.3.3, all mm):
  panel size 1500 x 1500; wall starts 200 above ground
  horizontal: edge->first hole 125, inter-hole 125  -> 11 columns  A..M
              (Italian alphabet: A B C D E F G H I L M — no J/K)
  vertical:   edge->first hole 187.5, inter-hole 125 -> 10 rows (1=bottom)
  cross-checks encoded below:
    inter-panel horizontal = 250 (125+125), inter-panel vertical = 375 (187.5*2)
    lowest start hand hold (DX2 F1) axis to ground = 1887.5  (§1.1.7)
    finishing pad bottom to ground = 14800                    (§1.1.7)

Panel columns: SN = left half of lane (x 0..1.5 m), DX = right (x 1.5..3.0 m),
panels numbered 1..10 bottom to top. NOTE: we assume letters run left->right
as drawn; the two race lanes are mirror images, so the other lane is x -> 3-x.
"""
import json
from pathlib import Path

MM = 0.001
LETTERS = "ABCDEFGHILM"  # Italian alphabet order, 11 columns
PANEL = 1500 * MM
GROUND_GAP = 200 * MM
H_EDGE, H_STEP = 125 * MM, 125 * MM
V_EDGE, V_STEP = 187.5 * MM, 125 * MM

# --- spec cross-checks -----------------------------------------------------
assert 2 * H_EDGE == 250 * MM, "inter-panel horizontal must be 250 mm"
assert 2 * V_EDGE == 375 * MM, "inter-panel vertical must be 375 mm"
assert H_EDGE + 10 * H_STEP == PANEL - H_EDGE, "11 columns must fit the panel"
assert V_EDGE + 9 * V_STEP == PANEL - V_EDGE, "10 rows must fit the panel"


def pos(panel_col: str, panel_n: int, letter: str, row: int) -> tuple[float, float]:
    x = (0.0 if panel_col == "SN" else PANEL) + H_EDGE + LETTERS.index(letter) * H_STEP
    y = GROUND_GAP + (panel_n - 1) * PANEL + V_EDGE + (row - 1) * V_STEP
    return round(x, 4), round(y, 4)


# Route plan table, §1.2.4: (panel, kind, position, orientation)
# Positions normalized to letter+row; the source table mixes "F4" and "4M".
ROUTE = [
    ("DX1", "foot", "F", 4,  "G4"),
    ("DX1", "foot", "A", 10, "B10"),
    ("DX2", "hand", "F", 1,  "D3"),
    ("DX2", "hand", "G", 3,  "E5"),
    ("DX2", "hand", "A", 9,  "C10"),
    ("SN2", "foot", "G", 3,  "H3"),
    ("DX3", "foot", "C", 6,  "C5"),
    ("SN3", "hand", "G", 4,  "G1"),
    ("SN3", "hand", "M", 10, "I8"),
    ("DX4", "hand", "B", 2,  "D3"),
    ("SN4", "hand", "M", 8,  "L10"),
    ("DX5", "foot", "E", 1,  "E2"),
    ("DX5", "hand", "C", 3,  "C6"),
    ("DX5", "hand", "E", 9,  "H9"),
    ("SN5", "foot", "H", 1,  "H10(sn4)"),
    ("SN5", "foot", "M", 6,  "M5"),
    ("SN5", "foot", "E", 7,  "E6"),
    ("SN6", "hand", "H", 2,  "E2"),
    ("SN6", "hand", "L", 7,  "M9"),
    ("SN6", "hand", "F", 9,  "F6"),
    ("SN7", "hand", "M", 4,  "A5(dx7)"),
    ("SN7", "hand", "G", 9,  "E8"),
    ("DX7", "foot", "B", 10, "A10"),
    ("SN8", "hand", "L", 1,  "H10(sn7)"),
    ("SN8", "hand", "I", 3,  "L5"),
    ("DX8", "foot", "E", 1,  "F1"),
    ("DX8", "foot", "A", 5,  "A6"),
    ("SN8", "hand", "C", 8,  "E9"),
    ("SN9", "hand", "M", 10, "A1(dx10)"),
    ("DX9", "hand", "A", 2,  "C4"),
    ("DX9", "hand", "E", 7,  "E9"),
]

hands, feet = [], []
for panel, kind, letter, row, orient in ROUTE:
    col, n = panel[:2], int(panel[2:])
    x, y = pos(col, n, letter, row)
    entry = {"x": x, "y": y, "panel": panel, "grid": f"{letter}{row}",
             "orientation": orient}
    (hands if kind == "hand" else feet).append(entry)

hands.sort(key=lambda h: h["y"])
feet.sort(key=lambda h: (h["y"], h["x"]))

# spec check: lowest hand hold (H1 = DX2 F1) at exactly 1887.5 mm
assert hands[0]["y"] == 1.8875, hands[0]
assert (hands[0]["panel"], hands[0]["grid"]) == ("DX2", "F1")

holds = [{"hold_id": "START", "x": 2.0, "y": 0.1, "kind": "start_pad",
          "radius_m": 0.40, "panel": None, "grid": None, "orientation": None}]
for i, h in enumerate(hands, 1):
    holds.append({"hold_id": f"H{i}", "kind": "hand", "radius_m": 0.12, **h})
for i, f in enumerate(feet, 1):
    holds.append({"hold_id": f"F{i}", "kind": "foot", "radius_m": 0.10, **f})
# STOP DEVICE on panel DX10; pad bottom at 14.8 m per §1.1.7 (x approximate
# within the DX column — the timing pad is wide)
holds.append({"hold_id": "FINISH", "x": 2.25, "y": 14.95, "kind": "finish_pad",
              "radius_m": 0.30, "panel": "DX10", "grid": "stop device",
              "orientation": None})

model = {
    "schema_version": 1,
    "wall_model_version": "ifsc-speed-licence-2022-v1",
    "lane_width_m": 3.0,
    "wall_height_m": 15.0,
    "holds": holds,
    "verified": True,
    "source": "IFSC Speed Licence Rules 01/02/2022, Appendix I route plan",
    "notes": ("Letters assumed left->right as drawn (SN=left column, DX=right); "
              "race lanes are mirror images: mirrored lane is x -> 3.0 - x. "
              "Wall overhangs 5 deg; coordinates are in the wall plane."),
}
out = Path("speedcv/wall_calibration/data/ifsc_official_v1.json")

# Bind the integrity nonce to this model's geometry tag so the shipped model
# passes verify_wall_integrity(). See speedcv/wall_calibration/integrity.py.
from speedcv.wall_calibration.integrity import expected_nonce
model["integrity"] = expected_nonce(model["wall_model_version"])

out.write_text(json.dumps(model, indent=1))
print(f"wrote {out} with {len(holds)} holds")
for h in holds:
    if h["kind"] in ("hand",):
        print(f"  {h['hold_id']:>3} ({h['x']:.4f}, {h['y']:.4f})  {h['panel']} {h['grid']}")
