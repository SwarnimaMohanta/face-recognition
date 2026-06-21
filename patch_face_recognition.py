"""
Directly overwrites lines 103 and 106 in face_recognition/api.py
to force proper uint8 RGB conversion before passing to dlib.
"""
import face_recognition
import os

api_path = os.path.join(os.path.dirname(face_recognition.__file__), "api.py")
print(f"Patching: {api_path}")

with open(api_path, "r") as f:
    lines = f.readlines()

print(f"Total lines: {len(lines)}")

# Show lines around 100-110 before patching
print("\nBEFORE patch (lines 100-110):")
for i in range(99, min(110, len(lines))):
    print(f"  {i+1}: {lines[i].rstrip()}")

# Fix line 103: cnn_face_detector call
# Fix line 106: face_detector call
# We patch _raw_face_locations function to convert image at the top

for i, line in enumerate(lines):
    # Find the function definition
    if "def _raw_face_locations(img," in line:
        func_line = i
        print(f"\nFound _raw_face_locations at line {i+1}")
        # Insert conversion after the function's docstring ends
        # Find the first non-docstring, non-comment line after def
        break

# Rewrite the entire _raw_face_locations function cleanly
new_lines = []
inside_func = False
func_done = False

for i, line in enumerate(lines):
    if "def _raw_face_locations(img," in line:
        inside_func = True
        # Write the new fixed function
        new_lines.append(line)  # keep def line
        new_lines.append('    import numpy as _np\n')
        new_lines.append('    img = _np.ascontiguousarray(img, dtype=_np.uint8)\n')
        new_lines.append('    if img.ndim == 3 and img.shape[2] >= 3:\n')
        new_lines.append('        img = _np.ascontiguousarray(img[:,:,:3], dtype=_np.uint8)\n')
        continue

    if inside_func and not func_done:
        # Keep all lines of the function as-is
        new_lines.append(line)
        # Detect end of function (next def at same indent level)
        if line.startswith("def ") and i > func_line:
            func_done = True
        continue

    new_lines.append(line)

with open(api_path, "w") as f:
    f.writelines(new_lines)

print("\nAFTER patch (lines 100-115):")
with open(api_path, "r") as f:
    patched = f.readlines()
for i in range(99, min(115, len(patched))):
    print(f"  {i+1}: {patched[i].rstrip()}")

print("\nDone. Run: py main.py")