# LLM-Based Parsing of Palm Oil Supply Chain Disclosures

> *"There's a lot in here. You might not know how to do all, or any of it. That's ok. The only way to learn is by trying. And the only way to begin is by beginning."*

## Project Background

### Partner Organization: Inclusive Development International
Inclusive Development International (IDI) supports communities around the world in defending their rights and resources against harmful corporate activities and internationally financed development projects. IDI works toward a world in ecological balance where businesses respect their human rights and environmental responsibilities.
As part of this mission, IDI monitors the palm oil supply chains of major consumer brands—companies like Nestlé, Johnson & Johnson, and Ferrero Rocher—by analyzing their publicly disclosed mill sourcing data. These disclosures take the form of PDF documents, typically 30–150 pages, consisting primarily of tabular data listing the palm oil mills each brand sources from. Accurate extraction of this data is essential for holding corporations accountable to their sustainability and human rights commitments.

### Problem Statement
1. IDI and the DSI currently rely on a manual, multi-step pipeline to convert PDF disclosures into structured data:
2. PDFs are processed through Adobe Acrobat desktop tool into spreadsheets.

The resulting files are manually reviewed for errors, and column names are cleaned and standardized.
This process is labor-intensive and does not scale well beyond a few dozen documents. The goal of this project is to evaluate whether LLM-based and other automated approaches can produce more accurate, lower-cost extraction of structured tabular data from these PDFs.

### Previous Work
Previous approaches to this problem have used off-the-shelf tools like AWS Textract or Adobe's PDF extract API, to generally successful but sometimes costly results. Open source PDF extraction libraries like Camelot can be highly effective, but require as much or more tinkering than using Adobe Acrobat and cleaning by hand.

## Project Goals
Your team is challenged to design and execute a *systematic benchmark* comparing multiple PDF-to-structured-data parsing methods. We will provide a corpus of real PDF disclosures along with a set of previously parsed and validated outputs that serve as ground truth for evaluation.

### Parsing Methods to Evaluate
The project should evaluate a representative subset of the following approaches (and may identify additional methods during the research phase):

#### Making tabular PDFs usable in data science:
- Pass raw PDF content directly to an LLM for extraction
- Use a library such as PyMuPDF or pdfplumber to convert PDF content to Markdown or XML, then pass to an LLM
- Convert PDF pages to images and pass to a vision-capable LLM or other Optical Character Recognition (OCR) tool

#### Diving deeper on LLM extraction techniques:
- Single-pass extraction: provide the full document (or large sections) and request structured output
- Multi-pass extraction: first extract column headers from early pages, then process the document chunk by chunk using the identified schema
- Post-processing pass: use an LLM to review and correct errors introduced by upstream PDF formatting issues

#### Evaluation Criteria
Each method should be evaluated on the following dimensions:
- Accuracy: measured against IDI's validated ground-truth outputs (e.g., cell-level precision and recall, column-mapping correctness)
- Robustness: performance across different document formats, lengths, and levels of structural complexity (e.g., Ferrero Rocher's 150-page narrative-heavy documents vs. a concise 30-page tabular disclosure)
- Cost: API and compute costs per document
- Latency: wall-clock time per document
- Maintainability: how much manual configuration or prompt engineering is required to handle a new brand's format

### Expected Column Mappings

Each PDF disclosure contains tabular data about palm oil mills in a company's supply chain. The expected columns to extract are listed below, though not every disclosure includes all of them:

| Column | Description |
|---|---|
| UML ID | Universal Mill List identifier |
| Mill Name | Name of the palm oil mill |
| Latitude | Mill latitude |
| Longitude | Mill longitude |
| Country | Country where the mill is located |
| Province | Province or state |
| District | District or regency |
| RSPO Status | Roundtable on Sustainable Palm Oil certification status |
| Mill Company Name | Company that operates the mill |
| Group Company Name | Parent group of the mill company |
| Parent Company Name | Ultimate parent company |

### Deliverables
- Benchmarking framework: A reproducible codebase that ingests PDFs, runs each parsing method, and scores outputs against ground truth.
- Benchmark report: A written analysis of results across methods, with recommendations for IDI's production pipeline. The report should include quantitative comparisons, qualitative observations about failure modes, and a cost–accuracy tradeoff analysis.
- Final presentation: A client-facing presentation summarizing findings and recommendations.

## First Week

In the first week, you absolutely must do the following:

- Clone the repo on your local machine. Make sure Docker Desktop is working.
- Open VS Code and create a new branch from `main` using your name (e.g., `lg/first-week` for "Launa Greer").
- Complete the tutorial described in `TUTORIAL.md`.
- Push your changes to GitHub.
- Describe what you learned that week in the bottom of the notebook and fill out all the remaining required sections.
- Push your changes to GitHub.
- Update the `First week crew manifesto` with your name. Whoever pushes first won't need to deal with a merge conflict later!!!!
- Push your changes to GitHub.
- On Github, make a pull request (PR) from your branch into `main`.
- If you have a merge conflict, resolve it using the instructions below.
- Once your merge conflict is resolved, ask the TA to review and approve the PR.
- Squash merge your branch into `main`. 

### First week crew manifesto
We, the undersigned, have done the first week miscellany.

#### Signed:
Vyshnavi Voleti 
Yuxuan Hu 
Jiayu Zhao


### How to handle a merge conflict

We use a **squash merge** strategy on GitHub — when a teammate's PR is merged to `main`, all their commits are combined into a single commit. This keeps `main` clean, but it means your branch's history now diverges from `main`. To stay up to date, use `git merge main` to pull the latest changes into your branch.

Here's the typical workflow:

#### 1. Attempt to merge code from main

When you are ready to merge your branch into `main` and have set up a PR (or you would like to grab someone else's approved work), save and commit your code and then run:

```bash
git checkout main
git pull
git checkout your-branch
git merge main
```

#### 2. If you hit a merge conflict

When `git merge main` reports conflicts, Git will mark the conflicting files. Open them and look for the conflict markers:

```
<<<<<<< HEAD
your changes
=======
changes from main
>>>>>>> main
```

Edit the file to keep the right content — sometimes that's yours, sometimes it's from `main`, sometimes it's a combination. Remove the conflict markers (`<<<<<<<`, `=======`, `>>>>>>>`) entirely.

Then:

```bash
# After resolving all conflicts in all files:
git add .
git commit -m "Merge main into your-branch"
git push
```

#### 3. Common scenarios

**Someone else's PR was merged before yours:**
Just merge main into your branch (step 1 above). If you both edited different files, it will merge cleanly. If you edited the same file (like the crew manifesto), you'll get a conflict — resolve it and commit.

**Your PR shows conflicts on GitHub:**
This means `main` has changed since you branched off. Pull the latest `main` and merge it into your branch locally (steps 1-2 above), push, and the PR will update.

**You haven't touched your branch in a while:**
Same fix — merge main in. The longer you wait, the more likely you'll have conflicts, so merge main into your branch regularly.

## Subsequent Weeks

Each week you are expected to commit and push a notebook that captures your work. Notebooks are your weekly artifacts — they should document what you intended to do, what you explored, what you found, and what you learned.  You will scaffold all notebooks used for the quarter as you complete the tutorial.

- **Title**: Week number, date, and your name
- **Collaboration**: Whom you collaborated with this week, if anyone, and a link to their notebook
- **Intention**: What are you trying to do in this notebook? Write this *before* you start working.
- **Imports**: All imports for the notebook
- **Exploration and Data Work**: Your analysis, experiments, and data processing
- **Key Outputs**: Charts, numbers, and other artifacts from the week
- **Learnings**: What did you learn from creating this notebook?



## Technical Expectations

### Core Technologies

We use Docker, Make and uv as part of our curriculum. If you are unfamiliar with them, it is strongly recommended you read over the following:
- [An introduction to Docker](https://docker-curriculum.com/)
- [An introduction to uv](https://realpython.com/python-uv/)

### Container-Based Development

**All code must be run inside the Docker container.** This ensures consistent environments across different machines and eliminates "works on my machine" issues.

### Environment Management with uv

We use [uv](https://docs.astral.sh/uv/) for Python environment and package management _inside the container_. uv handles:
- Virtual environment creation and management (replaces venv/pyenv)
- Package installation and dependency resolution (replaces pip)
- Project dependency management via `pyproject.toml`

**Important**: When running Python code, prefix commands with `uv run` to maintain the proper environment:

```bash
# Example: Running the CLI
uv run palmwatch --help

# Example: Running a notebook server
uv run jupyter lab

# Example: Running tests
uv run pytest
```

### Style
We use [`ruff`](https://docs.astral.sh/ruff/) to enforce style standards and grade code quality. This is an automated code checker that looks for specific issues in the code that need to be fixed to make it readable and consistent with common standards. `ruff` is run before each commit via [`pre-commit`](https://pre-commit.com/). If it fails, the commit will be blocked and the user will be shown what needs to be changed.

Once you have followed the quick setup instructions above for installing dependencies, you can run:
```bash
pre-commit run --all-files
```

You can also run `ruff` directly:
```bash
ruff check
ruff format
```
## Final Project Outcomes
After benchmarking three primary approaches — PyMuPDF + LLM Fallback, Surya OCR + RLHF, and Direct LLM Extraction — the recommended production pipeline is *PyMuPDF + LLM Fallback*, which achieved the best overall balance across accuracy, latency, cost, robustness, and maintainability.

The recommended evaluation pipeline uses ⁠ `PostprocessedTableEvaluator` ⁠, which normalizes extracted and expected tables before comparison to reduce failures caused by cosmetic formatting differences.

## Code Locations

•⁠  ⁠Recommended parser: ⁠ `src/palmwatch/parsers/pymupdf_llm_parser.py` ⁠\
•⁠  ⁠Recommended evaluator: ⁠ `src/palmwatch/evaluators/postprocessed_table_evaluator.py` ⁠

## Running the Recommended Pipeline

```bash
# Run on all pdfs
palmwatch run --parser PyMuPDFLLMParser --evaluator PostprocessedTableEvaluator


# Run on a specific company
palmwatch run --parser PyMuPDFLLMParser --evaluator PostprocessedTableEvaluator --filter "hershey/*"
```

## Final Report & Recommendations
•⁠  ⁠Full technical report: ⁠ `docs/PalmWatch_Final_Technical_Documentation.docx` \
•⁠  ⁠See Section 4 for the final recommendation and justificationt