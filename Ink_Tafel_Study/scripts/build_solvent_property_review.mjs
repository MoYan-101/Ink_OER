#!/usr/bin/env node
/**
 * Build the solvent-property review workbook from one curated run directory.
 *
 * Workbook authoring is deliberately limited to @oai/artifact-tool.  The
 * dependency must be supplied by load_workspace_dependencies; this script
 * never installs, locates, or substitutes another spreadsheet library.
 *
 * Usage once the managed spreadsheet runtime is available:
 *
 *   node build_solvent_property_review.mjs --data-dir RUN_DIR/data
 *   node build_solvent_property_review.mjs --data-dir RUN_DIR/data \
 *     --preview-dir /tmp/solvent_property_review_previews
 *
 * Runtime-independent contract checks:
 *
 *   node build_solvent_property_review.mjs --print-contract
 *   node build_solvent_property_review.mjs --validate-inputs RUN_DIR/data
 */

import fs from "node:fs/promises";
import path from "node:path";
import { pathToFileURL } from "node:url";

const CONTRACT = Object.freeze({
  version: "1.0",
  output: "solvent_property_review.xlsx",
  sheets: [
    {
      name: "Record Properties",
      input: "record_solvent_properties.csv",
      expectedRows: 97,
      requiredHeaders: ["record_id", "solvent_composition_key"],
    },
    {
      name: "Canonical Compositions",
      input: "canonical_solvent_properties.csv",
      expectedRows: 132,
      requiredHeaders: ["solvent_composition_key", "property_name"],
    },
    {
      name: "Measurements",
      input: "authoritative_property_measurements_snapshot.csv",
      expectedRows: 199,
      requiredHeaders: ["property_name", "source_id"],
    },
    {
      name: "Sources",
      input: "property_sources_review.csv",
      expectedRows: 35,
      requiredHeaders: [
        "source_id",
        "source_url",
        "source_file_id",
        "resource_url",
        "sha256",
        "hash_status",
      ],
    },
    {
      name: "Legacy Comparison",
      input: "legacy_property_comparison.csv",
      expectedRows: 388,
      requiredHeaders: ["property_name"],
    },
  ],
  qa: {
    name: "QA Summary",
    input: "property_proxy_qa.json",
  },
});

const COLORS = Object.freeze({
  navy: "#17324D",
  blue: "#2E5E87",
  paleBlue: "#EAF2F8",
  green: "#DDF2E5",
  greenText: "#17643A",
  amber: "#FFF1CC",
  amberText: "#8A5A00",
  red: "#FBE2E2",
  redText: "#9B2C2C",
  gray: "#EEF1F4",
  grayText: "#4B5563",
  border: "#CBD5E1",
  white: "#FFFFFF",
});

function usage() {
  return [
    "Usage:",
    "  build_solvent_property_review.mjs --print-contract",
    "  build_solvent_property_review.mjs --validate-inputs RUN_DIR/data",
    "  build_solvent_property_review.mjs --data-dir RUN_DIR/data [--preview-dir DIR]",
  ].join("\n");
}

function parseArgs(argv) {
  const parsed = {
    printContract: false,
    validateInputs: null,
    dataDir: null,
    previewDir: null,
  };
  for (let index = 0; index < argv.length; index += 1) {
    const token = argv[index];
    if (token === "--print-contract") {
      parsed.printContract = true;
    } else if (token === "--validate-inputs") {
      parsed.validateInputs = argv[index + 1] ?? null;
      index += 1;
    } else if (token === "--data-dir") {
      parsed.dataDir = argv[index + 1] ?? null;
      index += 1;
    } else if (token === "--preview-dir") {
      parsed.previewDir = argv[index + 1] ?? null;
      index += 1;
    } else if (token === "--help" || token === "-h") {
      console.log(usage());
      process.exit(0);
    } else {
      throw new Error(`Unknown argument: ${token}\n${usage()}`);
    }
  }
  return parsed;
}

/** Parse RFC-4180-style CSV solely for interface validation. */
function parseCsvRecords(text) {
  const rows = [];
  let row = [];
  let field = "";
  let quoted = false;
  for (let index = 0; index < text.length; index += 1) {
    const character = text[index];
    if (quoted) {
      if (character === '"' && text[index + 1] === '"') {
        field += '"';
        index += 1;
      } else if (character === '"') {
        quoted = false;
      } else {
        field += character;
      }
    } else if (character === '"') {
      quoted = true;
    } else if (character === ",") {
      row.push(field);
      field = "";
    } else if (character === "\n") {
      row.push(field.endsWith("\r") ? field.slice(0, -1) : field);
      rows.push(row);
      row = [];
      field = "";
    } else {
      field += character;
    }
  }
  if (quoted) {
    throw new Error("CSV ends inside a quoted field");
  }
  if (field.length > 0 || row.length > 0) {
    row.push(field.endsWith("\r") ? field.slice(0, -1) : field);
    rows.push(row);
  }
  return rows.filter((candidate) => candidate.some((value) => value !== ""));
}

async function validateInputs(dataDirValue) {
  const dataDir = path.resolve(dataDirValue);
  const csvFacts = [];
  for (const definition of CONTRACT.sheets) {
    const sourcePath = path.join(dataDir, definition.input);
    let text;
    try {
      text = await fs.readFile(sourcePath, "utf8");
    } catch (error) {
      throw new Error(`Missing required workbook input: ${sourcePath}`, { cause: error });
    }
    const records = parseCsvRecords(text);
    if (records.length === 0) {
      throw new Error(`CSV has no header row: ${sourcePath}`);
    }
    const headers = records[0].map((value) => value.trim());
    if (new Set(headers).size !== headers.length) {
      throw new Error(`CSV contains duplicate headers: ${sourcePath}`);
    }
    const missingHeaders = definition.requiredHeaders.filter(
      (header) => !headers.includes(header),
    );
    if (missingHeaders.length > 0) {
      throw new Error(
        `${definition.input} is missing required headers: ${missingHeaders.join(", ")}`,
      );
    }
    const rowCount = records.length - 1;
    if (definition.expectedRows !== null && rowCount !== definition.expectedRows) {
      throw new Error(
        `${definition.input} has ${rowCount} data rows; expected ${definition.expectedRows}`,
      );
    }
    const urlColumns = headers
      .map((header, index) => ({ header: header.toLowerCase(), index }))
      .filter(({ header }) => header.includes("url"));
    let remoteUrlCellsChecked = 0;
    let localReferenceCellsChecked = 0;
    for (let rowIndex = 1; rowIndex < records.length; rowIndex += 1) {
      for (const { index: columnIndex } of urlColumns) {
        const value = (records[rowIndex][columnIndex] ?? "").trim();
        if (value === "") continue;
        if (value.startsWith("../") || value.startsWith("./")) {
          localReferenceCellsChecked += 1;
          continue;
        }
        let parsedUrl;
        try {
          parsedUrl = new URL(value);
        } catch (error) {
          throw new Error(`Invalid source URL in ${definition.input}: ${value}`, {
            cause: error,
          });
        }
        if (!new Set(["http:", "https:"]).has(parsedUrl.protocol)) {
          throw new Error(`Unsupported source URL protocol in ${definition.input}: ${value}`);
        }
        remoteUrlCellsChecked += 1;
      }
    }
    csvFacts.push({
      ...definition,
      sourcePath,
      text,
      headers,
      rowCount,
      remoteUrlCellsChecked,
      localReferenceCellsChecked,
    });
  }

  const qaPath = path.join(dataDir, CONTRACT.qa.input);
  let qa;
  try {
    qa = JSON.parse(await fs.readFile(qaPath, "utf8"));
  } catch (error) {
    throw new Error(`Missing or invalid workbook QA input: ${qaPath}`, { cause: error });
  }
  if (qa === null || Array.isArray(qa) || typeof qa !== "object") {
    throw new Error(`${CONTRACT.qa.input} must contain a JSON object`);
  }
  return { dataDir, csvFacts, qa, qaPath };
}

function columnName(index) {
  let value = index + 1;
  let result = "";
  while (value > 0) {
    const remainder = (value - 1) % 26;
    result = String.fromCharCode(65 + remainder) + result;
    value = Math.floor((value - 1) / 26);
  }
  return result;
}

function safeTableName(sheetName) {
  return `${sheetName.replace(/[^A-Za-z0-9]/g, "")}Table`;
}

function widthForHeader(header) {
  const normalized = header.toLowerCase();
  if (normalized === "record_id") return 11;
  if (normalized.includes("url") || normalized.includes("doi")) return 42;
  if (
    normalized.includes("notes") ||
    normalized.includes("claim") ||
    normalized.includes("method") ||
    normalized.includes("title")
  ) {
    return 48;
  }
  if (normalized.includes("composition_key")) return 38;
  if (normalized.includes("source_id") || normalized.includes("reference_id")) return 28;
  if (normalized.includes("status") || normalized.includes("tier")) return 24;
  if (normalized.includes("property_name") || normalized.includes("mixture")) return 22;
  if (
    normalized.includes("value") ||
    normalized.includes("fraction") ||
    normalized.includes("temperature") ||
    normalized.includes("pressure") ||
    normalized.includes("uncertainty")
  ) {
    return 16;
  }
  return 18;
}

function isLongTextHeader(header) {
  const normalized = header.toLowerCase();
  return ["url", "doi", "notes", "claim", "method", "title", "composition_key"].some(
    (token) => normalized.includes(token),
  );
}

function isNumericHeader(header) {
  const normalized = header.toLowerCase();
  return [
    "value",
    "fraction",
    "temperature",
    "pressure",
    "uncertainty",
    "density",
    "viscosity",
    "surface_tension",
    "dielectric",
    "delta",
  ].some((token) => normalized.includes(token));
}

function addStatusFormatting(range) {
  const rules = [
    ["PASS", COLORS.green, COLORS.greenText],
    ["REVIEW", COLORS.red, COLORS.redText],
    ["INFO", COLORS.gray, COLORS.grayText],
    ["authoritative", COLORS.green, COLORS.greenText],
    ["measured_exact", COLORS.green, COLORS.greenText],
    ["strict", COLORS.green, COLORS.greenText],
    ["interpolated", COLORS.amber, COLORS.amberText],
    ["estimated", COLORS.amber, COLORS.amberText],
    ["candidate", COLORS.amber, COLORS.amberText],
    ["missing", COLORS.red, COLORS.redText],
    ["hold", COLORS.red, COLORS.redText],
    ["unverified", COLORS.gray, COLORS.grayText],
  ];
  for (const [text, fill, font] of rules) {
    range.conditionalFormats.add("containsText", {
      text,
      format: { fill, font: { color: font } },
    });
  }
}

function formatDataSheet(sheet, fact) {
  sheet.showGridLines = false;
  sheet.freezePanes.freezeRows(1);
  if (fact.headers.length > 1) sheet.freezePanes.freezeColumns(1);

  const finalColumn = columnName(fact.headers.length - 1);
  const finalRow = fact.rowCount + 1;
  const usedRange = sheet.getRange(`A1:${finalColumn}${Math.max(finalRow, 1)}`);
  const headerRange = sheet.getRange(`A1:${finalColumn}1`);
  headerRange.format = {
    fill: COLORS.navy,
    font: { bold: true, color: COLORS.white },
    verticalAlignment: "center",
    wrapText: true,
    borders: { preset: "outside", style: "thin", color: COLORS.navy },
  };
  headerRange.format.rowHeight = 34;

  if (fact.rowCount > 0) {
    const table = sheet.tables.add(`A1:${finalColumn}${finalRow}`, true, safeTableName(fact.name));
    table.style = "TableStyleMedium2";
    table.showFilterButton = true;
    table.showBandedColumns = false;
  }

  for (let index = 0; index < fact.headers.length; index += 1) {
    const header = fact.headers[index];
    const letter = columnName(index);
    const columnRange = sheet.getRange(`${letter}1:${letter}${Math.max(finalRow, 1)}`);
    columnRange.format.columnWidth = widthForHeader(header);
    if (isLongTextHeader(header)) {
      columnRange.format.wrapText = true;
      columnRange.format.verticalAlignment = "top";
    }
    if (isNumericHeader(header) && finalRow >= 2) {
      sheet.getRange(`${letter}2:${letter}${finalRow}`).format.numberFormat = "0.0000";
    }
    const normalized = header.toLowerCase();
    if ((normalized.includes("status") || normalized.includes("tier")) && finalRow >= 2) {
      addStatusFormatting(sheet.getRange(`${letter}2:${letter}${finalRow}`));
    }
  }
  usedRange.format.borders = {
    insideHorizontal: { style: "thin", color: "#E2E8F0" },
    bottom: { style: "thin", color: COLORS.border },
  };
  usedRange.format.autofitRows();
  headerRange.format.rowHeight = 34;
}

function flattenQa(value, prefix = "") {
  const rows = [];
  for (const [key, item] of Object.entries(value).sort(([left], [right]) =>
    left.localeCompare(right),
  )) {
    const fullKey = prefix ? `${prefix}.${key}` : key;
    if (item !== null && !Array.isArray(item) && typeof item === "object") {
      rows.push(...flattenQa(item, fullKey));
    } else {
      rows.push([fullKey, Array.isArray(item) ? JSON.stringify(item) : item]);
    }
  }
  return rows;
}

function buildQaSummary(workbook, facts, qa) {
  const sheet = workbook.worksheets.add(CONTRACT.qa.name);
  sheet.showGridLines = false;
  sheet.freezePanes.freezeRows(3);
  sheet.getRange("A1:D1").merge();
  sheet.getRange("A1").values = [["Solvent-property review — QA summary"]];
  sheet.getRange("A1:D1").format = {
    fill: COLORS.navy,
    font: { bold: true, color: COLORS.white },
    verticalAlignment: "center",
  };
  sheet.getRange("A1:D1").format.rowHeight = 34;
  sheet.getRange("A3:D3").values = [["Interface check", "Observed", "Expected", "Status"]];
  sheet.getRange("A3:D3").format = {
    fill: COLORS.blue,
    font: { bold: true, color: COLORS.white },
  };

  const checkRows = facts.map((fact) => [
    `${fact.name} data rows`,
    null,
    fact.expectedRows,
    null,
  ]);
  sheet.getRange(`A4:D${3 + checkRows.length}`).values = checkRows;
  for (let index = 0; index < facts.length; index += 1) {
    const row = 4 + index;
    const fact = facts[index];
    const bound = Math.max(fact.rowCount + 10, 1000);
    sheet.getRange(`B${row}`).formulas = [[
      `=MAX(COUNTA('${fact.name}'!$A$1:$A$${bound})-1,0)`,
    ]];
    if (fact.expectedRows === null) {
      sheet.getRange(`D${row}`).formulas = [[`=IF(B${row}>=0,"INFO","REVIEW")`]];
    } else {
      sheet.getRange(`D${row}`).formulas = [[
        `=IF(B${row}=C${row},"PASS","REVIEW")`,
      ]];
    }
  }
  const checksEnd = 3 + checkRows.length;
  addStatusFormatting(sheet.getRange(`D4:D${checksEnd}`));

  const qaHeaderRow = checksEnd + 3;
  sheet.getRange(`A${qaHeaderRow}:B${qaHeaderRow}`).values = [["QA metric", "Value"]];
  sheet.getRange(`A${qaHeaderRow}:B${qaHeaderRow}`).format = {
    fill: COLORS.blue,
    font: { bold: true, color: COLORS.white },
  };
  const qaRows = flattenQa(qa);
  if (qaRows.length > 0) {
    const qaEnd = qaHeaderRow + qaRows.length;
    sheet.getRange(`A${qaHeaderRow + 1}:B${qaEnd}`).values = qaRows;
    sheet.getRange(`A${qaHeaderRow}:B${qaEnd}`).format.borders = {
      insideHorizontal: { style: "thin", color: "#E2E8F0" },
      bottom: { style: "thin", color: COLORS.border },
    };
    sheet.getRange(`B${qaHeaderRow + 1}:B${qaEnd}`).format.wrapText = true;
  }
  const lastRow = qaHeaderRow + qaRows.length;
  sheet.getRange(`A1:A${lastRow}`).format.columnWidth = 46;
  sheet.getRange(`B1:B${lastRow}`).format.columnWidth = 58;
  sheet.getRange(`C1:C${lastRow}`).format.columnWidth = 14;
  sheet.getRange(`D1:D${lastRow}`).format.columnWidth = 16;
  sheet.getRange(`A1:D${lastRow}`).format.autofitRows();
  sheet.getRange("A1:D1").format.rowHeight = 34;
  return { sheet, lastRow };
}

async function loadArtifactTool() {
  try {
    return await import("@oai/artifact-tool");
  } catch (error) {
    throw new Error(
      [
        "@oai/artifact-tool is unavailable.",
        "Run this builder only in a load_workspace_dependencies-provided spreadsheet runtime.",
        "Do not install a substitute package or fall back to openpyxl/xlsxwriter.",
      ].join(" "),
      { cause: error },
    );
  }
}

async function buildWorkbook(validated, previewDirValue) {
  const { SpreadsheetFile, Workbook } = await loadArtifactTool();
  let workbook = null;
  for (const fact of validated.csvFacts) {
    if (workbook === null) {
      workbook = await Workbook.fromCSV(fact.text, { sheetName: fact.name });
    } else {
      await workbook.fromCSV(fact.text, { sheetName: fact.name });
    }
  }
  for (const fact of validated.csvFacts) {
    formatDataSheet(workbook.worksheets.getItem(fact.name), fact);
  }
  const qaSummary = buildQaSummary(workbook, validated.csvFacts, validated.qa);

  const qaInspection = await workbook.inspect({
    kind: "table",
    sheetId: CONTRACT.qa.name,
    range: `A1:D${Math.min(qaSummary.lastRow, 30)}`,
    include: "values,formulas",
    tableMaxRows: 30,
    tableMaxCols: 4,
    maxChars: 6000,
  });
  const formulaErrors = await workbook.inspect({
    kind: "match",
    searchTerm: "#REF!|#DIV/0!|#VALUE!|#NAME\\?|#N/A",
    options: { useRegex: true, maxResults: 300 },
    summary: "final formula error scan",
    maxChars: 4000,
  });
  const formulaErrorText = formulaErrors.ndjson ?? "";
  const formulaErrorTokens = /#REF!|#DIV\/0!|#VALUE!|#NAME\?|#N\/A/;
  if (formulaErrorTokens.test(formulaErrorText)) {
    throw new Error(`Workbook formula error scan failed:\n${formulaErrorText}`);
  }

  const renderFacts = [];
  const previewDir = previewDirValue ? path.resolve(previewDirValue) : null;
  if (previewDir) await fs.mkdir(previewDir, { recursive: true });
  const renderDefinitions = [
    ...validated.csvFacts.map((fact) => ({
      sheetName: fact.name,
      headerCount: fact.headers.length,
      rowEnd: Math.min(fact.rowCount + 1, 25),
    })),
    { sheetName: CONTRACT.qa.name, headerCount: 4, rowEnd: Math.min(qaSummary.lastRow, 40) },
  ];
  for (const definition of renderDefinitions) {
    for (let start = 0; start < definition.headerCount; start += 10) {
      const end = Math.min(start + 9, definition.headerCount - 1);
      const range = `${columnName(start)}1:${columnName(end)}${definition.rowEnd}`;
      const preview = await workbook.render({
        sheetName: definition.sheetName,
        range,
        scale: 1,
        format: "png",
      });
      const bytes = new Uint8Array(await preview.arrayBuffer());
      if (bytes.byteLength < 24) {
        throw new Error(`Rendered preview is empty for sheet/range: ${definition.sheetName} ${range}`);
      }
      const signature = [...bytes.slice(0, 8)];
      const isPng = signature.join(",") === "137,80,78,71,13,10,26,10";
      if (!isPng) {
        throw new Error(`Rendered preview is not PNG for sheet/range: ${definition.sheetName} ${range}`);
      }
      const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
      const width = view.getUint32(16);
      const height = view.getUint32(20);
      if (width < 100 || height < 40) {
        throw new Error(
          `Rendered preview is implausibly small for ${definition.sheetName} ${range}: ${width}x${height}`,
        );
      }
      if (previewDir) {
        const sheetToken = definition.sheetName.toLowerCase().replace(/[^a-z0-9]+/g, "_");
        const fileName = `${sheetToken}_${range.replace(/[^A-Za-z0-9]+/g, "_").toLowerCase()}.png`;
        await fs.writeFile(path.join(previewDir, fileName), bytes);
      }
      renderFacts.push({
        sheet: definition.sheetName,
        range,
        bytes: bytes.byteLength,
        width,
        height,
      });
    }
  }

  const outputPath = path.join(validated.dataDir, CONTRACT.output);
  const exported = await SpreadsheetFile.exportXlsx(workbook);
  await exported.save(outputPath);
  return {
    outputPath,
    qaInspection: qaInspection.ndjson ?? "",
    formulaErrorScan: formulaErrorText,
    renders: renderFacts,
  };
}

async function main() {
  const args = parseArgs(process.argv.slice(2));
  if (args.printContract) {
    console.log(JSON.stringify(CONTRACT, null, 2));
    return;
  }
  if (args.validateInputs) {
    const validated = await validateInputs(args.validateInputs);
    console.log(
      JSON.stringify(
        {
          ok: true,
          dataDir: validated.dataDir,
          inputs: validated.csvFacts.map(({ input, name, rowCount, headers }) => ({
            input,
            sheet: name,
            rowCount,
            headers,
          })),
          qaInput: validated.qaPath,
        },
        null,
        2,
      ),
    );
    return;
  }
  if (!args.dataDir) {
    throw new Error(`--data-dir is required\n${usage()}`);
  }
  const validated = await validateInputs(args.dataDir);
  const result = await buildWorkbook(validated, args.previewDir);
  console.log(JSON.stringify({ ok: true, ...result }, null, 2));
}

const cliArgv = globalThis.process?.argv;
const invokedDirectly =
  cliArgv?.[1] !== undefined &&
  import.meta.url === pathToFileURL(path.resolve(cliArgv[1])).href;

if (invokedDirectly) {
  main().catch((error) => {
    console.error(error.message);
    if (error.cause?.message) console.error(`Cause: ${error.cause.message}`);
    globalThis.process.exitCode = 1;
  });
}

export { CONTRACT, buildWorkbook, parseCsvRecords, validateInputs };
