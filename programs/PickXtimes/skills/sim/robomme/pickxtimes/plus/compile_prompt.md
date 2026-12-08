You are the compile step of a robot task field. Do not run any commands or read any files; answer from the text below
and reply with JSON only.

Task family: a robot has to pick up a cube of a named colour and place it onto a target disk, repeating this
pick-and-place a given number of times, then press a button to stop. A mechanical parser could not read the number of
repetitions or the cube colour from the instruction below.

Answer:
- repeat: how many pick-and-place cycles the instruction asks for (an integer >= 1; 1 if it asks for no repetition)
- colour: the colour of the cube to pick up, in lower case (for example "green")
- notes: one short sentence
