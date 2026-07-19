# Getting started with Lumen

Lumen is a fictional static site generator used here as sample content for retrieval demos.

Install Lumen with pip. Run `pip install lumen-ssg` in a Python 3.11 environment. The installer registers a `lumen` command on your path.

Create a new site with `lumen new mysite`. This scaffolds a `content/` directory for markdown pages, a `themes/` directory, and a `lumen.toml` configuration file at the project root.

Build the site with `lumen build`. Output HTML is written to the `public/` directory. Use `lumen serve` to preview the site locally on port 8080 with live reload.
