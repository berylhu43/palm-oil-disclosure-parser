# Tutorial: Building and Running Your First Parser

This walkthrough takes you from zero to a working end-to-end run.
By the end you will have:

1. Configured your environment and started a Docker container
2. Looked at a real PDF disclosure to understand the data
3. Scaffolded your notebook folder and loaded that PDF in a notebook
4. Written a parser that converts the PDF into a table
5. Tested the parser interactively
6. Run it across every PDF in the dataset and compared the extracted tables
   to the expected tables
7. Run the same thing from the command line

The project goal is to extract structured tables from palm oil supply-chain
disclosure PDFs. Each PDF contains supplier/mill data published by a company.
Your parser reads the raw PDF bytes and produces a pandas
DataFrame, which is then compared against a hand-verified expected table.

For general clinic expectations around code quality, documentation, and
repository standards, see the
[coding standards](https://github.com/dsi-clinic/the-clinic/blob/main/coding-standards/coding-standards.md).

## Prerequisites

Before you start, make sure you've completed the
[computer setup guide](https://github.com/dsi-clinic/the-clinic/blob/main/tutorials/clinic-computer-setup.md)
and have Docker, VS Code, and Make working on your machine. You should also have
[Box Drive](https://www.box.com/resources/downloads) installed and be signed in
with your UChicago account.

Mark the team data folder `dsi-core/clinic/2026-spring-palmwatch` as "available offline" to ensure
proper file syncing from within Docker containers. (Your mentor will have shared the
data folder with you.) Finally, install the [Dev Containers VS Code extension](https://marketplace.visualstudio.com/items?itemName=ms-vscode-remote.remote-containers)
from Microsoft if you have not done so already by clicking on the "Extensions" button and searching for the extension name. It will also be helpful to install the extension `vscode-pdf` so you can view PDF files within VS Code inself.

---

## Step 1: Configure Your Environment File

Open your cloned repository in VS Code, but **_do not open it as a DevContainer yet_** if prompted.

First, you'll need to tell the project where your data lives.
As previously stated, all input data is stored in Box and synced to your machine via
[Box Drive](https://www.box.com/resources/downloads). Your mentor will have
shared the data folder with you.

Open a new terminal in VS Code and then enter the following to copy the example environment file to a new file called `.env`:

```bash
cp .env.example .env
```

Next, open the `.env` file for editing and set `DATA_DIR` to the path where Box syncs the project data on your machine. On a Mac with the default Box Drive setup, it will look something like:

```
DATA_DIR=~/Library/CloudStorage/Box-Box/dsi-core/clinic/2026-spring-palmwatch
```

> **Tip:** If you're not sure where Box syncs, open Box Drive's preferences
> and look for the sync folder location.

---

## Step 2: Scaffold Notebooks

Inside the terminal, run:

```bash
make scaffold-notebooks NAME=your-name
```

Replace `your-name` with your actual name or GitHub username. For example, the technical advisor might write:

```bash
make scaffold-notebooks NAME=launa-greer
```

This command copies the
weekly notebook templates into `notebooks/your-name/weekly/` — you'll use
these throughout the project to record your work each week.

> **Tip:** Run this once per person. If the folder already exists, the command
> will err rather than overwrite your work.

---

## Step 3: Open the Project in a DevContainer

All of your work — notebooks and command-line runs — happens inside a Docker
container. This keeps everyone on the team using the exact same environment
regardless of what operating system they're on.

To develop in a container, click on the "Remote Status" button (marked by angle brackets, `><`) in the bottom lefthand corner of the screen.

Find the option **Reopen in Container** and select it.

VS Code will build a Docker container according to the configuration in compose.yaml and then open a new window connected to that container. Note that the "Remote Status" button now shows that you're in a container named "palmwatch-devcontainer". In the future, you can opt for VS Code to open the project in a DevContainer automatically.

The process may take a few seconds because the project has been configured to sync the uv environment whenever the container is launched.

> **Troubleshooting.** Confirm that Docker
> Desktop is running and that your terminal is a Unix shell (Terminal on Mac,
> WSL on Windows — *not* PowerShell). See the clinic
> [Docker FAQ](https://github.com/dsi-clinic/the-clinic/blob/main/tutorials/Docker.md)
> for common issues.

--

## Step 4: Verify Your Setup

Inside the container, run:

```bash
palmwatch --help
```

You should see a list of available commands. If you get a "command not found"
error, ask your TA or technical advisor for help.

---

## Step 5: Look at a Real PDF

Before writing any code, open one of the actual disclosure PDFs so you know
what you're working with. Navigate to the mounted `/project/data` folder and open:

```
pdfs/hershey/2020H2_hershey.pdf
```

Scroll through it. Notice that the document is mostly a big table listing
palm oil mills — with columns like Mill Name, UML ID, Country, Latitude,
Longitude, etc. Your parser's job is to turn this PDF into a structured
DataFrame with those columns.

Keep this PDF open as a reference while you work through the next steps.

---

## Step 6: Load the PDF in a Notebook

Now open `notebooks/your-name/weekly/week_01.ipynb`.

> **Note:** When VS Code asks you to select a kernel for the notebook, pick
> the Python interpreter that's already installed in the container. There
> should be only one option (`.venv`).

### Notebook guidelines

Notebooks in this project follow
[clinic standards](https://github.com/dsi-clinic/the-clinic/blob/main/coding-standards/coding-standards.md):

- Start with a **markdown cell** containing a title, your name, the date, and
  a brief description of what the notebook does.
- Keep each code cell to **10 lines or fewer**. If a cell is getting long,
  break it up.
- Keep the total notebook to **under 10 cells**. Notebooks are for
  *demonstrating* results, not for developing large amounts of logic.
- **Do not define functions in notebooks.** All reusable logic belongs in
  `.py` files under `src/`. Import it instead.
- **Do not use `! pip install ...`** in notebooks. All dependencies are
  managed in `pyproject.toml` and installed in the Docker image.
- Put all `import` statements in the **first code cell**.
- Remove any scratch/testing cells before you're done.

If you need to install additional packages, run `uv add <package-name>` in the DevContainer terminal.

### Load the PDF

In your first code cell, enable automatic reloading and put your imports:

```python
%load_ext autoreload
%autoreload 2

from palmwatch.io import load_pdfs
from palmwatch.settings import DATA_DIR
```

`%autoreload 2` tells the notebook to re-read your `.py` files every time you
run a cell. That way, when you edit your parser code and come back to the
notebook, you can just re-run the cell — no need to restart the kernel.

In the next cell, load the Hershey PDF you looked at in Step 4:

```python
pdfs = load_pdfs(DATA_DIR / "pdfs", glob_filter="hershey/2020H2_hershey")
key, pdf_bytes = next(iter(pdfs.items()))
print(key, len(pdf_bytes), "bytes")
```

You now have the raw bytes of that PDF in memory.

### What do raw PDF bytes look like?

Print the first 500 bytes to see what you're dealing with:

```python
pdf_bytes[:500]
```

You'll see something like `b'%PDF-1.7...'` followed by a mix of readable
strings and binary data. PDFs are a binary format — you can't just read them
as text. That's why we need a parsing library.

### Extracting text with pdfplumber

[pdfplumber](https://github.com/jsvine/pdfplumber) is a Python library that
can read PDF structure. Try extracting the text from the first page:

```python
import io
import pdfplumber

with pdfplumber.open(io.BytesIO(pdf_bytes)) as pdf:
    first_page = pdf.pages[0]
    print(first_page.extract_text()[:1000])
```

You'll see the text content of the page, but it's just a flat string — no
columns or rows. We need something more structured.

### Extracting tables with pdfplumber

pdfplumber can also detect and extract tables:

```python
with pdfplumber.open(io.BytesIO(pdf_bytes)) as pdf:
    first_page = pdf.pages[0]
    table = first_page.extract_table()
    print(f"{len(table)} rows, {len(table[0])} columns")
    for row in table[:5]:
        print(row)
```

Now you can see the data organized into rows and columns — much closer to a
DataFrame. This is the core of what your parser will do: use pdfplumber to
extract tables from every page and combine them into a single DataFrame.

---

## Step 7: Create a New Parser

Every parser lives in its own file inside
`src/palmwatch/parsers/`.
The framework discovers new parsers automatically — all you have to do is
drop a file in that folder.

In the VS Code window attached to the container, create a new file — for this
tutorial we'll call it `my_parser.py`:

```
src/palmwatch/parsers/my_parser.py
```

Paste in this starter template:

```python
"""Parser that extracts tables using pdfplumber."""

import io

import pandas as pd
import pdfplumber

from palmwatch.common import EXPECTED_COLUMNS
from palmwatch.parser import Parser


class SimplePdfPlumberParser(Parser):
    """Parse the first table found in a PDF using pdfplumber."""

    def parse_pdf(self, pdf_bytes: bytes) -> pd.DataFrame:
        """Extract and combine tables from every page of a PDF.

        Args:
            pdf_bytes: The raw bytes of a PDF file.

        Returns:
            A DataFrame containing the extracted table.
        """
        with pdfplumber.open(io.BytesIO(pdf_bytes)) as pdf:
            table = []
            for page in pdf.pages:
                page_table = page.extract_table()
                if page_table is not None:
                    table.extend(page_table)
        # Convert to dataframe
        df = pd.DataFrame(table[1:], columns=table[0])
        # Filter to expected columns
        df = df.loc[:, df.columns.intersection(EXPECTED_COLUMNS)]
        return df
```

That's a complete, working parser. The only method you *must* implement is
`parse_pdf`. It receives the raw bytes of a single PDF and returns a
DataFrame representing the extracted table.

### Check your code style

Before moving on, run the linter to make sure your code passes the project's
style checks:

```bash
pre-commit run --all-files
```

Fix any issues it reports. This same check runs automatically every time you
try to commit, so it's easier to fix things as you go.

---

## Step 8: Test Your Parser on the PDF

Go back to your notebook. You already have `pdf_bytes` loaded from Step 6.
Now import your parser and run it:

```python
from palmwatch.parsers.my_parser import SimplePdfPlumberParser

parser = SimplePdfPlumberParser()
table = parser.parse_pdf(pdf_bytes)
print(key, table.shape)
table.head()
```

This is the fastest feedback loop you have — use it often. Edit your parser,
save the file, re-run the cell, and see the updated results immediately.

> **If things get weird,** restart the kernel and re-run all cells. Autoreload
> handles most changes, but some (like renaming a class or changing
> inheritance) need a fresh kernel.

### What to check

- Does the DataFrame have the columns you expect?
- Do the values look reasonable compared to the PDF you opened in Step 4?
- Does it run without errors?

Once you're happy with the output on a handful of individual PDFs, move on
to running the full pipeline.

---

## Step 9: Run the Full Pipeline in a Notebook

Now you'll run your parser across all the Hershey PDFs and evaluate the
extracted tables against the expected tables.

In the same notebook (or a new one in the attached VS Code), run:

```python
from palmwatch.pipeline import run_pipeline
from palmwatch.settings import DATA_DIR

run_dir = run_pipeline(
    "SimplePdfPlumberParser",                      # the class name of your parser
    "TableEvaluator",                              # the evaluator to use
    expected_dir=DATA_DIR / "expected_tables",     # path to the expected tables
    pdf_filter="hershey/*",                        # run on Hershey PDFs only
)
print("Results saved to:", run_dir)
```

### What just happened?

`run_pipeline` does two things in sequence:

1. **Parsing** — loads every PDF, runs `parse_pdf` on each one, and
   saves each resulting DataFrame as a CSV file in a timestamped folder
   under your data directory.
2. **Evaluation** — compares each extracted table to the corresponding
   expected table and saves metrics (and any plots) into the same folder.

### Inspecting the results

The returned `run_dir` is a `Path` pointing to the output folder. You can
load and explore the evaluation results right in the notebook:

```python
import pandas as pd

eval_df = pd.read_json(run_dir / "evaluation.json").T
eval_df
```

Each row is one PDF. The `"status"` column is either `"evaluated"`,
`"missing_from_extracted"`, or `"missing_from_expected"`. Rows with
`"evaluated"` status also include `is_identical` (whether the extracted
table matches the expected table exactly), shape diagnostics, and
column-name diagnostics.

### Running parsing and evaluation separately

Sometimes you want to run parsing once and then try different evaluators on
the same tables, or re-evaluate without re-running parsing. You can split
the two steps:

```python
from palmwatch.pipeline import run_parsing, run_evaluation
from palmwatch.settings import DATA_DIR

# Run parsing only
run_dir = run_parsing("SimplePdfPlumberParser")

# Evaluate an existing run
run_evaluation("TableEvaluator", run_dir=run_dir, expected_dir=DATA_DIR / "expected_tables")
```

---

## Step 10: Run the Pipeline from the Command Line

Switch back to the terminal and attempt to run parsing and evaluation together:

```bash
palmwatch run --parser SimplePdfPlumberParser --evaluator TableEvaluator
```

To run on a subset of PDFs (e.g. only Hershey), add `--filter`:

```bash
palmwatch run \
    --parser SimplePdfPlumberParser \
    --evaluator TableEvaluator \
    --filter "hershey/*"
```

You can override the expected-tables directory with `--expected` if needed:

```bash
palmwatch run \
    --parser SimplePdfPlumberParser \
    --evaluator TableEvaluator \
    --expected /path/to/custom/expected_tables
```

You can also run parsing and evaluation as separate commands:

```bash
# Run parsing only
palmwatch parse --parser SimplePdfPlumberParser

# Evaluate an existing run (use the path printed by the parse command)
palmwatch evaluate \
    --evaluator TableEvaluator \
    --run-dir data/extracted_tables/SimplePdfPlumberParser/2025-01-15_14-30-00
```

To see all options for any command, add `--help`:

```bash
palmwatch run --help
```

---

## Quick Reference

### Code quality checklist

- [ ] Every file, class, and function has a docstring
  ([Google style](https://google.github.io/styleguide/pyguide.html#383-functions-and-methods))
- [ ] There is no commented-out code
- [ ] `pre-commit run --all-files` passes
- [ ] Notebooks have under 10 cells, each 10 lines or fewer
- [ ] Notebooks don't define functions — those belong in `src/`
- [ ] No `! pip install` in notebooks

### Useful links

- [Clinic coding standards](https://github.com/dsi-clinic/the-clinic/blob/main/coding-standards/coding-standards.md)
- [Computer setup guide](https://github.com/dsi-clinic/the-clinic/blob/main/tutorials/clinic-computer-setup.md)
- [Docker FAQ](https://github.com/dsi-clinic/the-clinic/blob/main/tutorials/Docker.md)
- [Well-documented code example](https://github.com/dsi-clinic/the-clinic/blob/main/coding-standards/code-example.md)

---

## What to Do Next

- **Iterate on your parser.** Change the logic in `parse_pdf`, re-test
  on single PDFs in a notebook, then re-run the full pipeline to see if your
  tables improve.
- **Look at the example code.** The files `example_parser.py` and
  `table_evaluator.py` in the source tree are short, readable references.
- **Ask your mentor** if you're not sure what evaluator to use, what the
  expected tables should look like, or how to interpret the evaluation results.
