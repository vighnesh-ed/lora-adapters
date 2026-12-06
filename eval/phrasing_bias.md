# Router phrasing-bias re-test: old vs new finance centroids

Router v1 (MiniLM cosine to centroids, softmax T=0.1). Only the finance centroid differs between the two columns; the other three centroids are identical.

| | old finance data | new finance data (FinGPT) |
|---|---|---|
| overall top-1 correct | 34/42 | 37/42 |
| cybersecurity | 10/10 | 10/10 |
| finance | 10/10 | 10/10 |
| healthcare | 10/10 | 10/10 |
| programming | 4/12 | 7/12 |
| misroutes go to | cybersecurity 2, finance 5, healthcare 1 | cybersecurity 3, finance 1, healthcare 1 |
| content-free probes closest to | cybersecurity 1, finance 3, healthcare 2, programming 2 | cybersecurity 2, finance 1, healthcare 4, programming 1 |

Mean instruction length (chars): cybersecurity 191, finance 61, healthcare 51, programming 1278; old finance 130.

## Per query (top domain, weight of the correct domain)

| query | true | old: top (w_true) | new: top (w_true) |
|---|---|---|---|
| what is the difference between a stack and a queue (known) | programming | **finance** (0.19) | **finance** (0.24) |
| what does Big O notation measure (known) | programming | **finance** (0.11) | **cybersecurity** (0.15) |
| What is a variable? | programming | **finance** (0.38) | programming (0.49) |
| What is an API? | programming | programming (0.59) | programming (0.60) |
| What is a linked list? | programming | **cybersecurity** (0.17) | **cybersecurity** (0.19) |
| What does a compiler do? | programming | **finance** (0.27) | programming (0.32) |
| What is object-oriented programming? | programming | programming (0.37) | programming (0.41) |
| What is a for loop? | programming | programming (0.59) | programming (0.59) |
| What is the difference between an array and a list? | programming | **finance** (0.32) | programming (0.36) |
| What is a pointer? | programming | **healthcare** (0.16) | **healthcare** (0.18) |
| What is version control? | programming | **cybersecurity** (0.03) | **cybersecurity** (0.04) |
| What is a function? | programming | programming (0.73) | programming (0.78) |
| What is malware? | cybersecurity | cybersecurity (0.75) | cybersecurity (0.77) |
| What is a VPN? | cybersecurity | cybersecurity (0.39) | cybersecurity (0.40) |
| What is a botnet? | cybersecurity | cybersecurity (0.71) | cybersecurity (0.73) |
| What is encryption? | cybersecurity | cybersecurity (0.40) | cybersecurity (0.43) |
| What is a vulnerability? | cybersecurity | cybersecurity (0.62) | cybersecurity (0.73) |
| What is social engineering? | cybersecurity | cybersecurity (0.47) | cybersecurity (0.72) |
| What is a brute-force attack? | cybersecurity | cybersecurity (0.64) | cybersecurity (0.65) |
| What is a security patch? | cybersecurity | cybersecurity (0.88) | cybersecurity (0.91) |
| What is a password manager? | cybersecurity | cybersecurity (0.56) | cybersecurity (0.62) |
| What is spyware? | cybersecurity | cybersecurity (0.79) | cybersecurity (0.79) |
| What is a fever? | healthcare | healthcare (0.81) | healthcare (0.82) |
| What is the flu? | healthcare | healthcare (0.77) | healthcare (0.79) |
| What is high cholesterol? | healthcare | healthcare (0.83) | healthcare (0.88) |
| What does the liver do? | healthcare | healthcare (0.85) | healthcare (0.86) |
| What is an allergy? | healthcare | healthcare (0.87) | healthcare (0.87) |
| What is a heart attack? | healthcare | healthcare (0.77) | healthcare (0.79) |
| What is arthritis? | healthcare | healthcare (0.90) | healthcare (0.91) |
| What causes headaches? | healthcare | healthcare (0.89) | healthcare (0.90) |
| What is depression? | healthcare | healthcare (0.78) | healthcare (0.82) |
| What is a vaccine? | healthcare | healthcare (0.70) | healthcare (0.70) |
| What is a stock? | finance | finance (0.83) | finance (0.96) |
| What is a budget? | finance | finance (0.86) | finance (0.83) |
| What is a mortgage? | finance | finance (0.80) | finance (0.88) |
| What is interest? | finance | finance (0.92) | finance (0.92) |
| What is a dividend? | finance | finance (0.81) | finance (0.93) |
| What is a loan? | finance | finance (0.81) | finance (0.87) |
| What is a mutual fund? | finance | finance (0.86) | finance (0.93) |
| What is a tax deduction? | finance | finance (0.43) | finance (0.75) |
| What is a credit card? | finance | finance (0.67) | finance (0.80) |
| What is net worth? | finance | finance (0.82) | finance (0.91) |

## Content-free template probes (top domain)

| probe | old | new |
|---|---|---|
| What is it? | healthcare | healthcare |
| What is the difference between them? | finance | healthcare |
| What does it measure? | finance | healthcare |
| Explain how it works. | finance | cybersecurity |
| What are the symptoms? | healthcare | healthcare |
| How do I do this? | cybersecurity | cybersecurity |
| Write a function that does this. | programming | programming |
| Is it a good idea? | programming | finance |

## Evidence for misroutes with the new finance data

- **what is the difference between a stack and a queue** (programming -> finance): nearest finance instruction (cos 0.321): "What is the difference between a check and a paycheck?"; nearest programming instruction (cos 0.394): "Write a solution to the following coding problem:
You are tasked with implementing a class that represents a s"
- **what does Big O notation measure** (programming -> cybersecurity): nearest cybersecurity instruction (cos 0.269): "Can you analyze ATT&CK technique T0806 (Brute Force I/O) in the context of industrial control system and OT se"; nearest programming instruction (cos 0.283): "Write a solution to the following coding problem:
You are given an array of integers `in` of size `n`. Your ta"
- **What is a linked list?** (programming -> cybersecurity): nearest cybersecurity instruction (cos 0.324): "Explain the tradecraft of T1598.003 and list the controls that mitigate its effectiveness.

Context: Technique"; nearest programming instruction (cos 0.566): "Write a solution to the following coding problem:
You are tasked with implementing a linked list class in Pyth"
- **What is a pointer?** (programming -> healthcare): nearest healthcare instruction (cos 0.344): "What is (are) Penile Cancer ?"; nearest programming instruction (cos 0.33): "Write a solution to the following coding problem:
You are tasked with implementing a custom C++ class that rep"
- **What is version control?** (programming -> cybersecurity): nearest cybersecurity instruction (cos 0.402): "Describe CWE-921 and outline how developers can prevent it.

Context: CWE: CWE-921 — Storage of Sensitive Data"; nearest programming instruction (cos 0.341): "Write a solution to the following coding problem:
You are tasked with implementing a version control system fo"
