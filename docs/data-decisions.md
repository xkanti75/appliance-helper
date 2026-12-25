# Data decisions: what we ingest and what we ignore

This records which parts of the appliance manuals go into the search index, which are left out, and why.
All page numbers are **PDF page numbers**, not the numbers printed on the page.

Last updated: 2026-12-24. Status: all seven manuals are ingested.

## Scope

The app answers questions about **setup, use and settings, maintenance, and troubleshooting (including error codes)**.
Content that doesn't help with those is left out.

273 of 641 pages are ingested, some of them only in part.

## Decisions

| # | Decision | Reason | Decided by |
|---|---|---|---|
| 1 | Ingest English only | Other languages repeat the same content and would produce duplicate results | Project owner |
| 2 | Ignore warranty and arbitration text; the app does not answer warranty questions | Out of scope; long legal text would crowd search results | Project owner |
| 3 | Ignore Sony sections that apply only to 3D or OLED models | Not needed for this TV | Project owner |
| 4 | Ignore regulatory notices (FCC, IC, CE and similar) and open-source notices | Don't help with setup or troubleshooting | Proposed, not objected to |
| 5 | Ignore covers, contents pages, indexes and memo pages | They match many searches but contain no answers | Proposed, not objected to |
| 6 | Ignore the general safety chapters at the front of the manuals; keep warnings that belong to a task | The general lists matched many searches without answering them. Warnings next to installation, cleaning and other steps still reach the answers | Project owner |
| 7 | Keep manufacturer support contacts | The app needs somewhere to send users when it has no answer | Proposed, not objected to |
| 8 | List pages explicitly instead of detecting language automatically | Detection wrongly marked the English washer cycle guide (pages 26-27) as Spanish | Proposed, not objected to |
| 9 | Read some pages as images instead of extracting their text | Text extraction loses or corrupts content there (see "Extraction method") | Proposed, not objected to |

## Pages by manual

| Manual | Total | Include | Count | Exclude |
|---|---|---|---|---|
| Dacor fridge (`Dacor-UserManual-DRS425300SR_DA.pdf`) | 196 | 4, 12, 13, 17-50, 68 | 38 | 1 cover; 2-3 contents; 5-11, 14-16 general safety; 51-62 warranty; 63-64 regulatory; 65 open source; 66-67 memo; 69-196 Spanish and French |
| LG washer (`LG_WM3700HVA_Washing_Machine_Manual.pdf`) | 172 | 3, 5, 6, 8-32, 34-48 | 43 | 1 cover; 2 contents; 4, 7 general safety; 33 regulatory and open source; 49-57 warranty; 58 memo; 59-172 Spanish and French, plus back cover |
| LG dryer (`LG_DLGX4081B_Dryer_Manual.pdf`) | 60 | 3, 6, 8-55, 60 | 51 | 1 cover; 2 contents; 4, 5, 7 general safety; 56-59 warranty |
| Sony TV (`sony_xbr_65X900E_guide.pdf`) | 117 | 6, 12-27, 32-90, 92-116 | 101 | 1-5 and 7-11 contents; 28-31 3D only; 91 OLED only; 117 index |
| KitchenAid microwave (`KitchenAid_Microwave_Manual.pdf`) | 16 | 4-15 | 12 | 1 cover; 2 contents; 3 general safety; 16 warranty |
| TP-Link Deco router (`Deco X5000_User Guide.pdf`) | 20 | 3-9, 19 | 8 | 1 cover; 2 contents; 10-18 and 20 regulatory |
| Nespresso Vertuo Next (`US_VERTUO_NEXT_USER_MANUAL.pdf`) | 60 | 4, 13-30, 32 | 20 | 1-2 covers; 3 contents; 5-8 general safety; 9-12 and 31 French; 33 warranty; 34-58 Spanish; 59-60 back cover |

### Pages ingested only in part

| Manual | Page | Keep | Drop |
|---|---|---|---|
| LG dryer | 45 | Smart Diagnosis section | Wireless module, FCC and open-source text |
| LG dryer | 6 | What to do about smoke, a burning smell, strange sounds or a gas leak | The rest of the general safety list |
| LG washer | 5, 6 | Same as the dryer | Same as the dryer |
| Dacor | 12, 13 | What to do about smoke, a burning smell or a gas leak | The rest of the general safety list |
| KitchenAid | 4 | Electrical and grounding requirements | General safety list and microwave exposure precautions |
| Nespresso | 4, 13-30, 32 | English text | French text |
| Sony TV | 6 | Section [2], "Using the Help Guide" | Contents list |
| Sony TV | 116 | End of section [170] | Index, section [171] |

### General safety chapters

Dryer page 3 is **kept** although it is a safety page: it is the only one that says what to do if you smell gas.

The emergency items on smoke, burning smells and gas leaks are kept for the washer, dryer and fridge. Without them the app said
the manual didn't cover smoke, and suggested cleaning a filter for a burning smell. The section title "Emergency: smoke, burning
smell or gas leak" is ours, because the manuals only list these items.

Some advice appears only in the dropped chapters, so the app no longer knows it. Examples: what to do if
an appliance is flooded, overheated liquid in the microwave, and most extension cord rules.

### Sony 3D and OLED sections

Some of these share a page with content we keep, so they are removed by the guide's own section number, not by page.

| Topic | Sections to drop | Pages |
|---|---|---|
| Watching in 3D | [24]-[27] | 27-32 |
| 3D picture problems | [102]-[105] | 88-90 |
| 3D glasses problems | [145]-[146] | 105-106 |
| OLED expert panel settings | [83] | 80-81 |
| OLED picture problems | [107]-[111] | 90-92 |

Sections [1], [113] and [171] are dropped too, because they only contain links to other sections.
The lists of links in sections [20], [78], [90] and [143] are removed with the other link lists.

Section [106], on page 90 between these, is **kept**: it covers app permission messages.
Passing 3D remarks in [55] and [65] are removed as well.

## Text cleaning on included pages

**Remove**

- Running headers, language tabs (`ENGLISH`, `EN`, `FR`) and printed page numbers
- Print-production footers, such as `DA68-03581B-02_Dacor_BRS7000_EN.indd 22` and `UM_VERTUO NEXT_Z1.indb 5`
- Sony "Related topics" link lists
- Repeated Nespresso "assistance videos" banners

**Don't remove**

- Safety warnings on the pages we include, even when repeated
- Lines containing only a number: in the LG manuals these are often step numbers. Remove only the printed page number.
- Table headings that repeat when a table continues on the next page

## Extraction method

Most pages use normal PDF text extraction. These 110 are read as images by an AI model, because text extraction fails.
The transcriptions are kept in `data/pages/`, so a page is only read again if its file is deleted.
The app's own pipeline read the LG pages with Claude, before the app switched to OpenAI. The API had no credit when the other manuals were added, so Claude Code read those
pages from the same images and saved them in the same place. Where the PDF contains text (Nespresso, Dacor), the
words were checked against it. The KitchenAid manual is a scan, so it couldn't be checked that way.

| Manual | Pages | Problem |
|---|---|---|
| KitchenAid | 4-15 | Scanned; no text in the file |
| Nespresso | 4, 13-30, 32 | English and French mixed on many pages, sometimes in the same table cell |
| Dacor | 43, 45, 46 | Troubleshooting causes land under the wrong symptom: "ice maker has just been installed" came out under "buzzing sound" |
| Dacor | 17-24 | Labels in drawings are scattered; button names are glued to the next word (`theFreezerbutton`) |
| Sony TV | 23, 24, 37, 42, 43 | Merged table cells: a value that covers two rows is lost or moves to the wrong row |
| Sony TV | 59 | List items lost |
| TP-Link Deco | 4 | Light colors are mixed up with the port descriptions beside them |
| LG washer | 30, 36, 37, 38, 47, 48 | Error codes are drawings, so they vanish from the text |
| LG washer | 8, 11-16, 18-22, 28, 29, 31, 32, 34, 35, 39 | Columns are mixed together, or labels in drawings are scattered |
| LG washer | 24-27, 41-46 | Tables: rows get the wrong category or a garbled label, and the shading that marks default settings is lost |
| LG dryer | 28, 29, 38, 42, 49, 50 | Display codes use a special font and come out wrong |
| LG dryer | 13, 14, 15 | **Safety issue:** `≥` and `≤` come out as `2` and `1`, so a clearance of "≥ 1″" becomes "21″" |
| LG dryer | 9, 36, 39 | Table words are split or garbled, and option marks are lost |
| LG dryer | 12, 16, 17, 19, 20, 23, 25, 26, 31, 32, 40, 41, 47 | Two columns are mixed together, so the steps of separate procedures are shuffled |

These codes were read from the page images. Use them to check the extracted text:

- **Washer (pages 47-48):** `IE`, `UE`, `dE`, `dE1`, `dE2`, `OE`, `tE`, `FE`, `PE`, `LE`, `Sud`, `PF`, `FF`, `CL`, `tCL`
- **Dryer (pages 29, 50):** `tE1`-`tE7`, `HS`, `PS`, `PF`, `nP`, `gAS`, `d80`, `d90`, `d95`. Plain extraction turns the last three into `d8O`, `dGO`, `dGs`.

Before adding a manual, compare its extracted tables with the page images. Look for symbol fonts, and for inch and metric values that don't match. Ingestion also warns about pages where two columns look mixed up; check those against the page image and add them to `image_pages` if the order is wrong.
Dacor pages 30 and 34 are flagged but were checked and are in the right order.

## Known issues in the manuals

We keep the original text and don't correct it. The app should report the disagreement.

- **Dacor water pressure:** 30-120 psi on page 42, 20-120 psi on page 45.
- **Washer extension cords:** page 10 says never to use an adapter or extension cord; page 16 says the same, then allows a UL-listed 3-prong one of up to 3 feet if necessary.
- **Washer waterproof items:** page 7 says to use the "Waterproof cycle", which this model doesn't have; page 18 says to use the Bedding cycle.
- **Nespresso descaling:** page 26 says it can't be interrupted or exited; page 30 explains how to exit it.
- **Nespresso blinking table:** page 29 sends English readers to page 31, but the English troubleshooting table is on page 30. The transcription names the table instead of the page.
- **Sony button icons:** some steps show a button as a picture, so the text reads "Press the button" without saying which one. The app shows the original page next to each source.
- **TP-Link model name:** the file is called Deco X5000, but the guide calls the product AX5000.
- **Same code, different meaning:** `PF` is a water level fault on the washer and a power fault on the dryer. Every chunk must be tagged with its appliance.

## Effect on the app

- **Warranty questions:** say they are out of scope and refer the user to the printed manual or the manufacturer. Test question Q37 covers this.
- **3D or OLED questions:** say the content isn't covered.
- **Anything else not indexed:** say it wasn't found; don't answer from general knowledge.
- **Unrelated requests** (weather, trivia, recipes): decline briefly, even when the answer is well known. Test questions Q58-Q67, Q80 and Q81 cover this.
- **Brand and model questions** ("What model is my router?"): answered from the list of manuals, without a search. The app knows which manuals it has, not what the user owns, so it says that. Anything else a manual could plausibly answer is searched. Test questions Q72-Q79 and Q88 cover this.
- **A picked appliance:** a question that doesn't point to another appliance is answered from the picked one's manual only, so `PF` gets one meaning instead of two. A question that names or clearly describes another appliance ignores the pick. Test questions Q83-Q88 cover this.

## Changing a decision

Update this file, the ingestion page list and any affected rows in `eval/questions.csv` together, then re-run ingestion.
Ingestion must also delete previously indexed chunks that are no longer included.
