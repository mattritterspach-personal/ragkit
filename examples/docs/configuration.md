# Configuration

All Lumen settings live in `lumen.toml` at the project root.

The `site` table sets global values: `title`, `base_url`, and `language`. The `base_url` value is required for correct sitemap and RSS generation.

Caching is controlled by the `cache` table. Set `cache.enabled = true` to reuse unchanged page renders between builds. The cache directory defaults to `.lumen-cache` and can be moved with `cache.dir`. Clear the cache with `lumen build --no-cache` when templates change in ways Lumen cannot detect.

Themes are selected with `theme = "name"` and must match a directory under `themes/`. Theme options go in the `theme_options` table and are passed to templates unchanged.
