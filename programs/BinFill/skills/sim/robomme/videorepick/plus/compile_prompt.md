You are the compile step of a robot task field. Do not run any commands or read any files; answer from the text below
and reply with JSON only.

Task family: the robot watched a video in which one of several identical objects was picked up and put down. It now
has to pick up and put down that same object a number of times, then press a button. A mechanical parser could not
read the number of pick-and-put-down cycles from the instruction below.

Answer:
- repeat: how many times the object must be picked up and put down (an integer >= 1)
- notes: one short sentence
