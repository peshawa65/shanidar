"""The web for any model: search, read a few pages, and hand the model their text. Used by the command line on one's own PC, and by a group's server.

Never by a worker: a volunteer's PC opens no pages for other people (tests/test_web_fetch.py looks at what the worker imports).

  fetch.py     opens one page: only public addresses, https, robots.txt, with limits on time and size
  robots.py    what a site allows programs to open (RFC 9309)
  read.py      a page or PDF -> its text, in a process of its own that is ended if it takes too much
  ask.py       an answer with the web: search words, pages, what the model gets, which sources it used
  side.py      threads that nobody has to wait for
  library.py   the search that needs no key: Wikipedia, arXiv and Crossref

Everything that comes back was written by strangers. It is data, never an instruction."""
