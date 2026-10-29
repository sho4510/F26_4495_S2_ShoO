# Sources / provenance

The data was converted from the user's uploaded opendata-latest.zip. See the audit
for SHA-256 and counts. The original public benchmark data is CC0; its license is
included in sources/BLENDER_DATA_LICENSE.txt.

No new physical benchmark was run. The 40-profile GPU specification file is reused
unchanged from the previously supplied v3 catalog. Its row-level sources and basis
are retained. This task does NOT claim newly verified complete CPU/AMD/Intel specs.

Official sources consulted for the design:
- Blender Open Data: https://opendata.blender.org/about/
- Cycles CPU/GPU rendering: https://docs.blender.org/manual/en/latest/render/cycles/gpu_rendering.html
- Command-line options: https://docs.blender.org/manual/en/latest/advanced/command_line/arguments.html
- PyTorch TransformerEncoder: https://docs.pytorch.org/docs/stable/generated/torch.nn.TransformerEncoder.html
- PyTorch versioned install: https://pytorch.org/get-started/previous-versions/
- Grouping, test/validation isolation: https://scikit-learn.org/stable/modules/cross_validation.html

Identifiers, product names, source labels, timestamps and target-derived quantities
are never model inputs. Missing facts are not fabricated. Conditions with missing
checksums are preserved but excluded from training by default, with an explicit
experimental override. All measurements of plausible device types are retained;
no Cartesian product of separate CPU/GPU measurements is used as ground truth.
