# Prediction Market Divergence Scanner

This project is a tool that scans, normalizes, and compares prediction market data from Polymarket and Kalshi to find and flag significant probability divergences. It generates a markdown report and an interactive HTML dashboard.

## Requirements

- Python **3.13.5**
- Dependencies listed in `requirements.txt`

### Install Dependencies

```bash
pip install -r requirements.txt
```

## Usage

### Case 1: Normal Operation (Unrestricted APIs)

If you have unrestricted access to the Polymarket and Kalshi APIs, you can run the scanner directly:

```bash
python divergence_scanner.py
```
This will fetch live data from both platforms, compare them, and generate the output files in the `output/` directory.

### Case 2: Restricted APIs

If your access to the prediction market APIs is blocked or restricted, you must first inject synthetic/backup sample data to simulate real API volume and probabilities.

1. **First**, run the sample data injection script:
   ```bash
   python inject_sample_data.py
   ```
   *This creates mock responses that the main script can fall back to when the live APIs fail.*

2. **Then**, run the divergence scanner:
   ```bash
   python divergence_scanner.py
   ```
   *The scanner will attempt to hit the live APIs, fail (due to restrictions), and automatically fall back to the backup data generated in step 1.*

## Viewing the Dashboard

After running the scanner, an interactive HTML dashboard is generated in the `output` directory. You can open it in your default web browser:

```bash
# On Windows
start output/dashboard.html

# On macOS
open output/dashboard.html

# On Linux
xdg-open output/dashboard.html
```

## Connecting to Notion

The scanner prepares output that is ready to be exported to a Notion dashboard for easy sharing and tracking.

### Method 1: Manual Export (No Setup Required)
If you don't have an automated integration set up, you can easily export the data manually:
1. Open your Notion workspace and create a new page for your divergence reports.
2. Locate the generated markdown file at `output/divergence_report.md` in your project folder.
3. Open the markdown file in any text editor and copy all the contents.
4. Paste the copied contents directly into your Notion page. Notion will automatically parse the markdown and format all headings, tables, and lists.

### Method 2: Automated Integration via Notion MCP
For automated integration, a connected Notion MCP (Model Context Protocol) is required. This allows your local agent environment to sync files automatically.

1. Install and configure your Notion MCP server following your specific environment's setup guide.
2. Provide the Notion MCP with an integration token generated from your [Notion Integrations dashboard](https://www.notion.so/my-integrations).
3. Ensure the integration has access to the target Notion page where you want the report synced.
4. Have your AI agent or MCP client read the `output/divergence_report.md` or `output/kalshi_raw.json` files and use the MCP's tools to create or update blocks on the connected Notion page.
