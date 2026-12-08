# Assignment on Distributed Matrix Multiplication Using MPI
## CSE-230710007059

This project multiplies two fixed-size 5 x 5 matrices in parallel using MPI and C.

## How it works

1. The master process (rank 0) initializes matrices A and B.
2. Matrix A is divided into row blocks and distributed among the processes.
3. Each worker receives its assigned rows of A and the complete matrix B.
4. Each process calculates the corresponding rows of the result matrix C.
5. Workers send their partial result rows back to the master.
6. The master combines and prints the final result.

## MPI communication

This implementation uses point-to-point communication:

- `MPI_Send()` sends row counts, starting row indices, matrix data, and partial results.
- `MPI_Recv()` receives work assignments and partial results.

The row distribution handles uneven division when the number of processes does not divide 5 evenly. It also supports more processes than matrix rows; processes assigned zero rows still participate in the communication protocol.

## Compile

```bash
mpicc matrix_multiply_mpi.c -o matrix_multiply_mpi
```

## Run

```bash
mpirun -np 3 ./matrix_multiply_mpi
```

On Windows, the executable may be named `matrix_multiply_mpi.exe`, depending on your MPI compiler.

## Requirements

- A C compiler
- An MPI implementation such as MPICH or Open MPI
