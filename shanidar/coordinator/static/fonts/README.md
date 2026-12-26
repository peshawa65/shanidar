# Fonts of the web page

Served by the coordinator itself, so that no visitor's browser contacts another server. Both families are under the SIL Open Font License 1.1; keep the licence files with them.

- **IBM Plex Sans, IBM Plex Mono** (`OFL-IBM-Plex.txt`): the files Google Fonts serves (v23), unchanged. "Plex" is a reserved font name: don't change these files.
- **Archivo** (`OFL-Archivo.txt`): Google Fonts' v25, reduced with fontTools to the width (85) and weights (600-700) the page uses, a quarter of the size.

A changed file needs a new name: browsers keep the old one for a year. The list of files is in `../index.html` (`@font-face`).
