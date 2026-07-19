# Deployment

Lumen builds plain static files, so any static host works.

For object storage hosts, sync the `public/` directory after a build. A typical pipeline runs `lumen build` and then uploads `public/` with your provider's CLI. Set `base_url` in `lumen.toml` to the final site URL before building.

For CI deployments, cache the `.lumen-cache` directory between runs to speed up builds. Pin the Lumen version in your requirements file so builds stay reproducible.

Lumen emits a `sitemap.xml` and an RSS feed at `feed.xml` by default. Disable either with `sitemap = false` or `rss = false` in the `site` table.
