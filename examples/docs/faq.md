# FAQ

Common questions about Lumen.

Why is my build slow? Enable the render cache with `cache.enabled = true` in `lumen.toml`. Most slow builds come from re-rendering unchanged pages.

Why are my links broken after deploy? Check `base_url` in the `site` table. Lumen prefixes all absolute links with this value at build time.

Can I write pages in something other than markdown? No. Lumen only renders markdown files found under `content/`. Files with other extensions are copied to `public/` unchanged.

How do I change the port for local preview? Run `lumen serve --port 3000`. The default port is 8080.
