---
name: add-model
description: Port a new diffusion model into FastVideo, or add a new variant or checkpoint of a supported one. Use when the work adds a transformer, VAE, encoder or pipeline, registers a Hugging Face model ID, writes a checkpoint converter, or when a port loads but its output is wrong.
---

# Add a Model

The how-to is the [porting guide](../../../docs/contributing/coding_agents.md).
Read it first. This skill covers what the guide does not: which path to take,
what has to be proven, and the files that ports often miss.

## Pick the smallest change

1. **New checkpoint of a supported model.** Add its ID to `hf_model_paths` in
   `fastvideo/registry.py` and a preset if its defaults differ. Write no new
   model code.
2. **Same architecture with other sizes or one changed block.** Extend the
   existing config and model behind a config field.
3. **New architecture.** Follow the full guide. Copy the shape of the closest
   existing port, not the largest one.

Check the checkpoint's own config files before choosing. Names mislead: two
releases of one family can use different architectures.

## Stop and ask when

- there is no reference implementation or no access to the weights
- the license does not allow the use
- the port needs a change to a shared stage, loader or attention backend that
  other models use

## Order of work

Finish each step before starting the next. A wrong component hidden inside a
full pipeline takes far longer to find.

1. Pin the reference: repository commit and weights revision, written in
   `tests/local_tests/<family>/README.md`.
2. Port one component. Load it with no missing or unexpected keys, except those
   you list with a reason.
3. Prove that component against the reference with the same inputs, dtype and
   attention backend.
4. Repeat for each component, then wire the pipeline.
5. Prove the whole pipeline with the same starting noise, then watch the video.

Read the `AGENTS.md` in every directory you edit, and search
`.agents/lessons/` for `category: porting`.

## Files that ports often miss

| File | Why |
| --- | --- |
| `fastvideo/models/registry.py` | Maps component class names to modules |
| `fastvideo/registry.py` | `register_configs(...)`, and the family's presets in the preset groups near the end |
| `docs/design/inference_schema_parity_inventory.yaml` | A test compares it with every pipeline config field |
| `.github/scripts/plan_merge_ci.py` | Selects which GPU tests a change to this model runs |
| `docs/inference/support_matrix.md` | Where users look for supported models |
| `examples/inference/basic/basic_<model>.py` | The smallest runnable example |
| `docs/generate_examples.py` | Lists the families whose examples get pages |
| `fastvideo/tests/ssim/` | Output regression test; seed it with the `seed-ssim-references` skill |

For the cookbook entry, use the `add-cookbook-recipe` skill.

## Gotchas

- **A skipped parity test is not a pass.** These tests skip without the
  reference, the weights or a GPU.
- **`strict=False` hides mistakes.** Use it to list keys while you write the
  mapping, never in the finished loader.
- **A video that looks fine can still be wrong.** Small dtype errors look normal
  and fail parity.
- **An error that grows with depth** usually means a dtype change at a block
  boundary. See the flash attention lesson.
- **Test with two GPUs** if the model claims sequence parallelism. Results must
  match one GPU.
- **Keep casts out of converters** unless you know which tensors must stay in
  fp32.

## Done means

- Each component and the full pipeline have a parity result with numbers, the
  hardware and the exact command.
- The example runs from a clean checkout using the public model ID.
- `pytest fastvideo/tests/api/test_schema_parity_inventory.py` passes.
- The PR says what was not tested. Never report a GPU result you did not see.
