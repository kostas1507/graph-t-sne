// 5 slides, 4 minutes. typst compile report/slides.typ
#set page(width: 25.4cm, height: 14.29cm, margin: (x: 1.4cm, top: 1.1cm, bottom: 0.9cm),
  footer: context [#set text(size: 9pt, fill: luma(120)); Κ. Πατσατζάκης (ΑΕΜ 11037) — t-SNE με Barnes–Hut #h(1fr) #counter(page).display() / 5])
#set text(lang: "el", font: "Noto Sans", size: 15pt)
#show math.equation: set text(font: "New Computer Modern Math")
#set table(stroke: 0.4pt + luma(170), inset: (x: 6pt, y: 4pt))
#show table: set text(size: 12pt)
#let title(t) = block(below: 0.7em, text(size: 22pt, weight: "bold", fill: rgb("#1f4e9c"), t))
#let big(x) = text(size: 22pt, weight: "bold", fill: rgb("#d64e67"), x)

#title[Μία κλίση του t-SNE σε μεγάλους γράφους]
$ (partial C)/(partial y_i) = 4 ( underbrace(sum_(j:(i,j) in E) p_(i j) (1+d_(i j)^2)^(-1) (y_i - y_j), "έλξη: sparse × dense, " O("nnz"))
  - underbrace(1/Z sum_(j != i) (1+d_(i j)^2)^(-2) (y_i - y_j), "άπωση: quadtree + Barnes–Hut, " approx O(n log n)) ) $
#v(0.4em)
- *P*: $beta_i$ με bisection ανά γραμμή, συμμετρικοποίηση με δυαδική αναζήτηση
- *Έλξη*: ένα πέρασμα ανά γραμμή, το $A_(i j)$ φτιάχνεται επί τόπου
- *Τέσσερις εκδόσεις*: σειριακή, Pthreads, OpenMP, OpenCilk, με κοινό σειριακό πυρήνα (`kernels.c`)
- Ryzen 7 5800: 8 πυρήνες / 16 νήματα, 30 GB/s · $u = 10$, $theta = 0.5$
- #big[Όλες οι εκδόσεις, για κάθε p: ίδια bits] (ίδιο hash σε 22 εκτελέσεις ανά γράφο)

#pagebreak()
#title[Quadtree: σειρά Morton, χτίσιμο ανά επίπεδο]
#grid(columns: (1.15fr, 1fr), gutter: 1cm,
  [
    + Κωδικός Morton (30 + 30 bits), *merge sort*
    + Κάθε κελί = *διάστημα* `[lo, hi)` των ταξινομημένων σημείων
    + *Ανά επίπεδο*: τεταρτημόρια με δυαδική αναζήτηση, prefix sum για τα παιδιά
    + Φύλλο: $<= m = 16$ σημεία ή ίδιος κωδικός (60% των σημείων του DBLP συμπίπτουν!)
    + Κέντρα μάζας από κάτω προς τα πάνω
    + Διάσχιση με στοίβα, *σειρά Morton*, κελί $=$ σώμα αν $r_"diag" < theta d$ και δεν περιέχει το $y_i$
  ],
  [
    #set text(size: 14pt)
    #show table: set text(size: 13pt)
    #table(columns: 3,
      [], [*OpenMP*], [*OpenCilk*],
      [γραμμές], [`dynamic,256`], [`cilk_for`],
      [sort], [`omp task`], [`cilk_spawn`],
      [επίπεδα], [`parallel for`], [`cilk_for`],
      [διάσχιση], [`dynamic,256`], [`cilk_for`],
    )
    *Pthreads*: μία ομάδα νημάτων ανά φάση, μπλοκ ίσου nnz ή δυναμικά κομμάτια (atomic), barrier ανά επίπεδο.
  ],
)

#pagebreak()
#title[Ακρίβεια, $m$, $theta$ και άμεση $O(n^2)$]
#image("figures/tree.pdf", width: 100%)
#grid(columns: (1fr, 1fr), gutter: 1cm,
  [- Σφάλμα $F^"rep"$: 0,6–0,9%, $Z$: 0,4–0,5%
   - $beta$, $F^"attr"$: $10^(-4)$ (k49), 0 (μη βεβαρημένοι)],
  [- k49: Barnes–Hut #big[30–35× ταχύτερος]
   - άμεση ταχύτερη μόνο για $N lt.tilde 500$],
)

#pagebreak()
#title[Επιτάχυνση: τι την περιορίζει]
#v(-0.4em)
#image("figures/speedup.pdf", width: 92%)
#v(-0.3em)
#set text(size: 13.5pt)
#grid(columns: (1fr, 1fr), gutter: 0.8cm,
  [- *Διάσχιση* ×8,5–9,9: υπολογιστική, 8 πυρήνες + SMT
   - *P* ×7–8: βαθμοί 1–3.299 → `static` 185 ms, `dynamic` 128 ms],
  [- *Έλξη* ×2,7 (DBLP): 24 από 30 GB/s → *μνήμη*
   - *Δέντρο* ×3,5: σειριακή συγχώνευση, region ανά επίπεδο
   - DBLP: #big[2,06 s → 0,26 s]],
)

#pagebreak()
#title[Πρόβλεψη για το DBLP και ένα bug]
#set text(size: 16pt)
#grid(columns: (1fr, 1fr), gutter: 1cm,
  [
    Κλιμάκωση του Amazon (nnz ή $n log n$):
    #show table: set text(size: 15pt)
    #table(columns: 4,
      [*φάση*], [*πρόβλ.*], [*μέτρ.*], [*λόγος*],
      [διάσχιση], [1089 ms], [1070 ms], [0,98],
      [$P$], [810 ms], [910 ms], [1,12],
      [έλξη], [116 ms], [42 ms], [*0,36*],
      [δέντρο], [43 ms], [33 ms], [0,76],
    )
    #set text(size: 14pt)
    Έλξη: οι γείτονες στο DBLP είναι *κοντά στη μνήμη* (διάμεσος $|i-j| = 70$ έναντι 96.362) → 1,4 αντί 3,8 ns ανά ακμή
  ],
  [
    *Bug*: η OpenCilk έδινε άλλο hash
    - διαφορά στο τελευταίο bit → όχι λογικό λάθος
    - gcc: `a*b+c` → FMA (μία στρογγυλοποίηση), clang: όχι
    - διόρθωση: `-ffp-contract=off` → ίδια bits παντού
    #v(1.2em)
    #set text(size: 13pt)
    Κώδικας και έλεγχοι: agent Claude Code, μοντέλο Claude Opus 5.5
  ],
)
