# Graph Community Detection using PySpark

This project implements scalable graph-based community detection using **PySpark**.

It includes two approaches:
- GraphFrames-based community detection
- Custom implementation of the Girvan-Newman algorithm from scratch

---

## Overview

The goal is to detect communities in a user-user graph built from shared business reviews.

Two users are connected if they have reviewed at least **N common businesses**.

---

## Task 1 — Community Detection (GraphFrames)

- Constructed a user-user graph
- Applied **Label Propagation Algorithm (LPA)**
- Extracted communities
- Sorted output by:
  - Community size
  - Lexicographical order

---

## Task 2 — Girvan-Newman Algorithm (From Scratch)

### Implemented:
- Edge betweenness centrality using **BFS**
- Shortest path counting
- Bottom-up credit propagation
- Iterative edge removal

### Optimization:
- Recomputed betweenness after each edge removal
- Calculated **modularity** at each step
- Selected partition with **maximum modularity**

---

## Key Concepts

- Graph theory
- Breadth-First Search (BFS)
- Betweenness centrality
- Modularity optimization
- Community detection
- Distributed computing with Spark RDD

---

## Tech Stack

- Python
- PySpark (RDD-based)
- GraphFrames (for Task 1)

---

## How to Run

### Task 1

```bash
/opt/spark/spark-3.1.2-bin-hadoop3.2/bin/spark-submit \
--packages graphframes:graphframes:0.8.2-spark3.1-s_2.12 \
task1.py <threshold> <input_file> <output_file>

### Task 2

```bash
/opt/spark/spark-3.1.2-bin-hadoop3.2/bin/spark-submit \
task2.py <threshold> <input_file> <betweenness_output> <community_output>
