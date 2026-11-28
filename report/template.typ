// Report template: page layout, typography and helpers.
// Every path given to the helpers below is relative to the repository root and starts with "/",
// so compile with the repository as root:  bash report/build.sh
// Fonts come from report/fonts/ (build.sh passes --font-path and ignores system fonts), so the PDF
// is the same on any machine.

#import "@preview/cmarker:0.1.10"

// ---------------------------------------------------------------------------
// Typography
// ---------------------------------------------------------------------------
// Body: Source Serif 4. Headings, captions, tables, running header: Inter. Code: JetBrains Mono.
// New Computer Modern (built into Typst) is the fallback for any glyph the fonts above lack.
#let serif = ("Source Serif 4", "New Computer Modern")
#let sans = ("Inter", "New Computer Modern")
#let mono = ("JetBrains Mono", "DejaVu Sans Mono")
#let math-font = "New Computer Modern Math"

#let accent = rgb("#1f3a5f")
#let muted = luma(95)
#let rule-colour = luma(120)

// ---------------------------------------------------------------------------
// Draft vs final
// ---------------------------------------------------------------------------
// `bash report/build.sh final` passes --input final=true: any #todo left in the text then stops
// the build, so an unfinished placeholder can never reach the submitted PDF.
#let final = sys.inputs.at("final", default: "false") == "true"

// A placeholder for text still to be written. `src` names where the facts come from.
#let todo(body, src: none) = {
  if final { panic("unfinished #todo left in the report") }
  block(
    width: 100%,
    inset: (x: 9pt, y: 7pt),
    radius: 2pt,
    fill: rgb("#fff6e0"),
    stroke: (left: 2.5pt + rgb("#d89a00")),
    breakable: true,
  )[
    #set text(font: sans, size: 8.5pt)
    #set par(justify: false, leading: 0.55em)
    #text(weight: "semibold", fill: rgb("#7a5600"))[To write.] #body
    #if src != none [
      #linebreak()#text(fill: muted)[Source: #src]
    ]
  ]
}

// ---------------------------------------------------------------------------
// Figures and tables from the experiments
// ---------------------------------------------------------------------------

// Captions can have a short form for the List of Figures / Tables (`short:`); the full caption is
// shown under the figure itself.
#let in-outline = state("in-outline", false)
#let caption-for(caption, short) = if short == none { caption } else {
  context if in-outline.get() { short } else { caption }
}

// A PNG produced by an analyze.py script, e.g. fig("/E2_checkpointing/plots/max_batch.png", [..]).
#let fig(path, caption, short: none, width: 100%, label: none) = {
  let f = figure(image(path, width: width), caption: caption-for(caption, short))
  if label == none { f } else [#f #label]
}

// Several PNGs side by side in one figure: figs("/a.png", "/b.png", caption: [..], short: [..]).
#let figs(..paths, caption: none, short: none, columns: 2, label: none) = {
  let f = figure(
    grid(columns: columns, gutter: 8pt, ..paths.pos().map(p => image(p))),
    kind: image,
    caption: caption-for(caption, short),
  )
  if label == none { f } else [#f #label]
}

// A figure still to be captured by hand (e.g. a Nsight Systems screenshot). Shows a dashed box with
// what to capture; like #todo, it stops a final build.
#let screenshot(what, caption, short: none, height: 6cm, label: none) = {
  if final { panic("screenshot placeholder left in the report") }
  let f = figure(
    block(
      width: 100%,
      height: height,
      stroke: (paint: luma(150), thickness: 0.8pt, dash: "dashed"),
      fill: luma(248),
      radius: 3pt,
      inset: 14pt,
      align(center + horizon)[
        #set text(font: sans, size: 8.5pt, fill: luma(80))
        #text(weight: "semibold")[Screenshot to capture] \
        #v(0.2em)
        #what
      ],
    ),
    kind: image,
    caption: caption-for(caption, short),
  )
  if label == none { f } else [#f #label]
}

// A Markdown table written by an analyze.py script (E*/results/*.md), rendered with cmarker.
// Headings inside the file (e.g. "### E2: ...") are dropped: the figure caption replaces them.
// `size` shrinks wide tables.
#let mdtable(path, caption, short: none, size: 8pt, label: none, outlined: true) = {
  let md = read(path).split("\n").filter(l => not l.trim().starts-with("#")).join("\n")
  let f = figure(
    kind: table,
    outlined: outlined,
    caption: caption-for(caption, short),
    {
      set text(size: size)
      cmarker.render(md)
    },
  )
  if label == none { f } else [#f #label]
}

// ---------------------------------------------------------------------------
// Appendix: lettered headings (A, A.1, ...)
// ---------------------------------------------------------------------------
#let appendix(body) = {
  set heading(numbering: "A.1", supplement: [Appendix])
  counter(heading).update(0)
  body
}

// ---------------------------------------------------------------------------
// Title page
// ---------------------------------------------------------------------------
#let title-page(title, subtitle, course, institution, authors, date, abstract) = {
  set page(header: none, footer: none, numbering: none)
  set par(justify: false)
  v(2.4cm)
  align(left)[
    #text(font: sans, size: 9pt, weight: "semibold", tracking: 0.14em, fill: accent)[#upper(course)]
    #v(0.1cm)
    #text(font: sans, size: 9pt, fill: muted)[#institution]
    #v(1.4cm)
    #block(stroke: (left: 3pt + accent), inset: (left: 14pt, y: 4pt))[
      #text(font: sans, size: 26pt, weight: "bold", fill: accent)[#title]
      #v(0.25cm)
      #text(size: 13pt, style: "italic", fill: luma(60))[#subtitle]
    ]
    #v(1.6cm)
    #grid(
      columns: (auto,) * calc.min(authors.len(), 3),
      column-gutter: 2.4em,
      row-gutter: 1em,
      ..authors.map(a => [
        #text(font: sans, size: 10.5pt, weight: "semibold")[#a.name] \
        #text(font: sans, size: 8.5pt, fill: muted)[#a.id]
      ]),
    )
    #v(0.8cm)
    #text(font: sans, size: 9.5pt, fill: muted)[#date]
  ]
  if abstract != none {
    v(1fr)
    block(width: 100%, inset: (top: 10pt), stroke: (top: 0.5pt + luma(180)))[
      #text(font: sans, size: 8.5pt, weight: "semibold", tracking: 0.12em, fill: accent)[ABSTRACT]
      #v(0.1cm)
      #set text(size: 10pt)
      #set par(justify: true)
      #abstract
    ]
    v(1.2cm)
  }
}

// ---------------------------------------------------------------------------
// Document setup
// ---------------------------------------------------------------------------
#let report(
  title: "",
  short-title: "",
  subtitle: "",
  course: "",
  institution: "",
  authors: (),
  date: "",
  abstract: none,
  body,
) = {
  set document(title: title, author: authors.map(a => a.name))

  set text(font: serif, size: 10pt, lang: "en", region: "gb")
  set par(justify: true, leading: 0.66em, spacing: 1.05em)
  show raw: set text(font: mono, size: 0.84em)
  show math.equation: set text(font: math-font)
  set math.equation(numbering: "(1)")

  set page(
    paper: "a4",
    margin: (x: 2.2cm, top: 2.5cm, bottom: 2.3cm),
    header-ascent: 35%,
    header: context {
      // Running header: short title on the left, current chapter on the right.
      let page-no = here().page()
      let on-page = query(heading.where(level: 1)).filter(h => h.location().page() == page-no)
      let before = query(heading.where(level: 1).before(here()))
      let hd = if on-page.len() > 0 { on-page.first() } else if before.len() > 0 { before.last() }
      let chapter = if hd != none {
        if hd.numbering != none {
          numbering(hd.numbering, ..counter(heading).at(hd.location()))
          h(0.5em)
        }
        hd.body
      }
      set text(font: sans, size: 7.5pt, fill: muted)
      grid(columns: (1fr, 1fr), align(left, short-title), align(right, chapter))
      v(-0.4em)
      line(length: 100%, stroke: 0.4pt + luma(190))
    },
    numbering: "i",
    footer: context {
      let n = here().page-numbering()
      if n != none { align(center, text(font: sans, size: 8pt, fill: muted, counter(page).display(n))) }
    },
  )

  // Headings in Inter, numbered 1, 1.1, 1.1.1; chapters start a new page.
  set heading(numbering: "1.1")
  show heading: set text(font: sans, fill: accent)
  show heading: set block(sticky: true)
  show heading.where(level: 1): it => {
    // Chapters start a new page; the titles of the contents / figure / table lists do not.
    if it.outlined { pagebreak(weak: true) }
    set text(size: 19pt, weight: "bold")
    block(above: 0.3cm, below: 1cm)[
      #if it.numbering != none [
        #text(fill: accent.lighten(35%))[#counter(heading).display(it.numbering)]#h(0.55em)
      ]#it.body
    ]
  }
  show heading.where(level: 2): set text(size: 12pt, weight: "semibold")
  show heading.where(level: 2): set block(above: 1.5em, below: 0.8em)
  show heading.where(level: 3): set text(size: 10pt, weight: "semibold")
  show heading.where(level: 3): set block(above: 1.3em, below: 0.65em)

  // Contents: chapter entries in Inter with space above them.
  show outline.entry.where(level: 1): set text(font: sans, weight: "semibold", size: 9.5pt)
  show outline.entry.where(level: 1): set block(above: 1.1em)

  // Figures: captions in Inter, below images and above tables, with a bold label.
  show figure: set block(breakable: false, above: 1.5em, below: 1.5em)
  // Tables stay on one page; the appendix allows long tables to break.
  show figure.where(kind: table): set block(breakable: false)
  show figure.where(kind: table): set figure.caption(position: top)
  show figure.caption: set text(font: sans, size: 8.5pt)
  show figure.caption: set par(justify: false, leading: 0.55em)
  show figure.caption: it => context block(width: 100%, align(left)[
    #text(weight: "semibold", fill: accent)[#it.supplement #it.counter.display(it.numbering)]#h(0.7em)#it.body
  ])

  // Tables in Inter, booktabs style: rules above and below, a thin rule under the header,
  // no vertical lines, light banding.
  show table: set text(font: sans, size: 8pt)
  show table: set par(justify: false)
  set table(
    stroke: (x, y) => if y == 0 { (bottom: 0.5pt + rule-colour) },
    inset: (x: 0.5em, y: 0.4em),
    align: left + horizon,
    fill: (x, y) => if y > 0 and calc.even(y) { luma(246) },
  )
  show table.cell.where(y: 0): set text(weight: "semibold")
  show table: it => block(stroke: (top: 0.8pt + rule-colour, bottom: 0.8pt + rule-colour), it)

  // Short captions inside the List of Figures / Tables.
  show outline: it => {
    in-outline.update(true)
    it
    in-outline.update(false)
  }

  // Links and cross-references in the accent colour.
  show link: set text(fill: accent)
  show ref: set text(fill: accent)

  // Lists
  set list(indent: 0.6em, body-indent: 0.5em, marker: text(fill: accent)[•])
  set enum(indent: 0.6em, body-indent: 0.5em)

  // Bibliography slightly smaller.
  show bibliography: set text(size: 9.5pt)

  // Front matter (title page, contents) with roman page numbers.
  title-page(title, subtitle, course, institution, authors, date, abstract)
  counter(page).update(1)

  body
}

// ---------------------------------------------------------------------------
// Raw traces archived on Google Drive (gitignored in the repository; uploaded 28 Nov 2026,
// folder shared "anyone with the link can view"). One folder per experiment's profiles/raw/.
// ---------------------------------------------------------------------------
#let raw-traces-url = "https://drive.google.com/drive/folders/1qGTZ8O2--1FvIJuc0sVntmS5SuLKcZgG"
#let raw-trace-folders = (
  E0: "https://drive.google.com/drive/folders/15L62-SiEcl-o6G6D-nxUj8OO0dKkKLGY",
  E1: "https://drive.google.com/drive/folders/1abyMcZsmIjQ_yu5kBkRjHtYsr0S3U_8x",
  E2: "https://drive.google.com/drive/folders/1i-n51fKd88k-7wke_XyuHlz4vixuKswM",
  E3: "https://drive.google.com/drive/folders/1VlHQIuGX4COVjlzPUIvsZX9RvkDEB0S0",
  E4: "https://drive.google.com/drive/folders/1fC-NM2ayghfWd6KQFPk7Ij-BAOiNWr64",
  E5: "https://drive.google.com/drive/folders/16dshtCr468N7L3Egn78BHFtOUY9Pi0hE",
  E6: "https://drive.google.com/drive/folders/1ShdcRKqnqeuzujfwWYPvF6j1XPREzGuC",
  E7: "https://drive.google.com/drive/folders/1upQDlSB-YffoQiW-eDLp-m0HxW-Cy2aR",
)
// Link to one experiment's raw-trace folder, e.g. #trace-link("E2") or #trace-link("E5")[PCIe traces].
#let trace-link(exp, ..body) = {
  let b = body.pos()
  link(raw-trace-folders.at(exp), if b.len() > 0 { b.at(0) } else [#exp raw traces])
}
