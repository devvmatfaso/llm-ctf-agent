# LLM Agent System on Generating Exploit for CTF challenges
BSc thesis: a local LLM agent system tested on binary CTF challenges
Supervisor: Prof. Claudio Ferretti
Co-supervisor: Prof. Fabio Sartori 

A minimal Python program that runs a locally hosted LLM (Qwen2.5-Coder-14B-Instruct) as an agent: at each step it reasons, proposes a command, sees the output and decides what to do next.

# Architecture

```
0. START POINT: system prompt + binary file
1. generate response
2. check stop condition
  2.1 if <DONE> -> stop program
  2.2 else keep going
3. extract command
4. validate command
5. execute command
6. observe output and back to 1.

```
Allowed tools are static-analysis utilities and small scripts in python3.

# Results
The scaffold was tested on five reverse-engineering CTF challenges of increasing difficulty, for a total of around 250 runs, comparing a step-by-step prompt with a free-form one.

Telling the model how to proceed helped more than giving it freedom. With the free-form prompt it often found the answer but didn't stop correctly (false negative)

When the solution requires understanding the program's logic, the model gets lost.

# Acknowledgements

Computational resources provided by hpc-ReGAInS@DISCo, University of Milano-Bicocca. 
