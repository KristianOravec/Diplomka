#import "@git/fi-muni-thesis:1.0.0": fithesis, thesis_bibliography, appendix

#show: fithesis.with(
  title: [Tuning Budget Estimation Library for KTT],
  author: [Bc. Kristián Oravec],
  advisor: [doc. RNDr. Jiří Filipovič, Ph.D.],
  department: [Department of Computer Systems and Communications],
  faculty_name: [Faculty of Informatics],
  thesis_type: [Master's Thesis],
  place: "Brno",
  semester: "Spring 2027",
  declaration_body: [
    Hereby I declare that this thesis is my original work and that all sources
    used are properly cited.
  ],
  thanks_body: [TODO],
  abstract_body: [TODO],
  keywords: ("autotuning", "KTT", "tuning budget", "CUDA", "dynamic autotuning"),
)

#include "chapters/chapter-01.typ"

#thesis_bibliography(read("refs.bib", encoding: none))