You are the compile step of a robot task field. Do not run any commands or read any files; answer from the text below
and reply with JSON only.

Task family: a robot has to put a given number of cubes of each named colour into a bin, then press a button. Cubes of
other colours are distractors. A mechanical parser could not read the requested numbers from the instruction below.

Answer:
- counts: one entry per colour the instruction asks for, with the colour name in lower case (for example "red") and the
  number of cubes of that colour to put into the bin (an integer >= 1)
- notes: one short sentence
