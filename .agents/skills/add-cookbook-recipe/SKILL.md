---
name: add-cookbook-recipe
description: Add or change a model's cookbook page, serving recipe or editable settings in the FastVideo docs. Use when a supported model needs a cookbook entry, when editing docs/cookbook/recipes, docs/assets/cookbook-recipes.json, docs/cookbook/options.yaml or examples/serving, or when the cookbook build or its tests fail.
---

# Add a Cookbook Recipe

The model must already run in FastVideo. If it does not, stop: this skill does
not cover ports. The field reference is the
[recipe guide](../../../docs/contributing/cookbook_configuration.md).

## Pick what to add

| You want | Edit |
| --- | --- |
| A model card with a command to copy | `docs/assets/cookbook-recipes.json` |
| Settings that users edit and download as YAML | Also `examples/serving/<name>.yaml` and `docs/cookbook/recipes/<model>.yaml` |
| A different starting value | The baseline in `examples/serving/`, not the recipe |
| A different label or allowed range | `overrides` in the recipe, or `docs/cookbook/options.yaml` if every model needs it |

Most models need only the first row. An editable recipe also needs a server
runtime that supports the task. Check the table in
`docs/cookbook/serving-coverage.md` before you start.

## Steps

1. Copy the closest existing entry. For an editable CUDA recipe, start from
   `docs/cookbook/recipes/wan21-t2v-14b.yaml`.
2. Take every value from a checked-in example, the model's presets or the model
   card. Do not guess resolutions, frame counts or step counts.
3. Update the family guide, `docs/cookbook/<family>.md`.
4. For an editable recipe, also do these:
   - Add the page to `recipePages` and the model ID to `backendModels` in
     `docs-site/lib/cookbook-pages.ts`.
   - Add `docs-site/content/cookbook/<family>/<model>.mdx` and its route in
     `docs-site/navigation.json`.
   - Add a row to `docs/cookbook/serving-coverage.md` and
     `examples/serving/README.md`.
5. Run the checks. They need Node 22.13 or newer and no GPU:

   ```bash
   npm ci --prefix docs
   npm run build:catalog --prefix docs
   npm run test:cookbook --prefix docs
   npm run check:cookbook --prefix docs
   node docs/js/build-cookbook-config.mjs --preview <model>/<deployment>
   ```

6. Open the page in the docs site and copy its command. It must match the
   baseline you started from.

## Gotchas

- **One model path belongs to one recipe file.** Add a second runtime as another
  deployment in the same file.
- **`default` does not set a value.** Starting values come only from the
  baseline YAML.
- **Quote exclusions**, as in `"!server.output_dir"`. YAML reads a bare `!` as a
  tag.
- **A wildcard also picks up options added later.** Use exact paths when the list
  must not change.
- **Do not commit `docs/assets/cookbook-config/`.** The build generates it.
- **These checks do not start a server.** They cannot show that a recipe runs or
  fits on a GPU.

## Evidence

Say "source-backed" unless someone ran the recipe. A claim that it runs needs
the GPU, the command and the date. A claim that it fits needs a memory
measurement. The labels are in the
[serving documentation contract](../../../docs/contributing/serving_documentation_contract.md).
