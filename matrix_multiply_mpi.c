#include <stdio.h>
#include <mpi.h>

#define N 5

static void initialize_matrices(int A[N][N], int B[N][N]) {
    for (int i = 0; i < N; i++) {
        for (int j = 0; j < N; j++) {
            A[i][j] = (i + 1) + (2 * j);
            B[i][j] = ((i + j) % 3) + 1;
        }
    }
}

static void multiply_rows(int rows, int A[rows][N],
                          int B[N][N], int C[rows][N]) {
    for (int i = 0; i < rows; i++) {
        for (int j = 0; j < N; j++) {
            C[i][j] = 0;
            for (int k = 0; k < N; k++) {
                C[i][j] += A[i][k] * B[k][j];
            }
        }
    }
}

int main(int argc, char *argv[]) {
    int rank, size;
    int A[N][N], B[N][N], C[N][N];

    MPI_Init(&argc, &argv);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    const int base = N / size;
    const int remainder = N % size;

    if (rank == 0) {
        initialize_matrices(A, B);

        int local_rows = base + (rank < remainder);
        int local_start = rank * base + (rank < remainder ? rank : remainder);
        int local_A[local_rows > 0 ? local_rows : 1][N];
        int local_C[local_rows > 0 ? local_rows : 1][N];

        for (int i = 0; i < local_rows; i++) {
            for (int j = 0; j < N; j++) {
                local_A[i][j] = A[local_start + i][j];
            }
        }

        if (local_rows > 0) {
            multiply_rows(local_rows, local_A, B, local_C);
            for (int i = 0; i < local_rows; i++) {
                for (int j = 0; j < N; j++) {
                    C[local_start + i][j] = local_C[i][j];
                }
            }
        }

        /* Distribute each worker's row block and the complete matrix B. */
        for (int worker = 1; worker < size; worker++) {
            int rows = base + (worker < remainder);
            int start = worker * base +
                        (worker < remainder ? worker : remainder);

            MPI_Send(&rows, 1, MPI_INT, worker, 10, MPI_COMM_WORLD);
            MPI_Send(&start, 1, MPI_INT, worker, 11, MPI_COMM_WORLD);

            if (rows > 0) {
                MPI_Send(&A[start][0], rows * N, MPI_INT,
                         worker, 12, MPI_COMM_WORLD);
            }

            MPI_Send(&B[0][0], N * N, MPI_INT, worker, 13, MPI_COMM_WORLD);
        }

        /* Collect partial result blocks from the workers. */
        for (int worker = 1; worker < size; worker++) {
            int rows, start;

            MPI_Recv(&rows, 1, MPI_INT, worker, 14,
                     MPI_COMM_WORLD, MPI_STATUS_IGNORE);
            MPI_Recv(&start, 1, MPI_INT, worker, 15,
                     MPI_COMM_WORLD, MPI_STATUS_IGNORE);

            if (rows > 0) {
                MPI_Recv(&C[start][0], rows * N, MPI_INT,
                         worker, 16, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
            }
        }

        printf("\nMatrix A:\n");
        for (int i = 0; i < N; i++) {
            for (int j = 0; j < N; j++) printf("%4d", A[i][j]);
            printf("\n");
        }

        printf("\nMatrix B:\n");
        for (int i = 0; i < N; i++) {
            for (int j = 0; j < N; j++) printf("%4d", B[i][j]);
            printf("\n");
        }

        printf("\nResult Matrix C = A x B:\n");
        for (int i = 0; i < N; i++) {
            for (int j = 0; j < N; j++) printf("%4d", C[i][j]);
            printf("\n");
        }
    } else {
        int rows, start;

        MPI_Recv(&rows, 1, MPI_INT, 0, 10,
                 MPI_COMM_WORLD, MPI_STATUS_IGNORE);
        MPI_Recv(&start, 1, MPI_INT, 0, 11,
                 MPI_COMM_WORLD, MPI_STATUS_IGNORE);

        int local_A[rows > 0 ? rows : 1][N];
        int local_C[rows > 0 ? rows : 1][N];

        if (rows > 0) {
            MPI_Recv(&local_A[0][0], rows * N, MPI_INT,
                     0, 12, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
        }

        MPI_Recv(&B[0][0], N * N, MPI_INT,
                 0, 13, MPI_COMM_WORLD, MPI_STATUS_IGNORE);

        if (rows > 0) {
            multiply_rows(rows, local_A, B, local_C);
        }

        MPI_Send(&rows, 1, MPI_INT, 0, 14, MPI_COMM_WORLD);
        MPI_Send(&start, 1, MPI_INT, 0, 15, MPI_COMM_WORLD);

        if (rows > 0) {
            MPI_Send(&local_C[0][0], rows * N, MPI_INT,
                     0, 16, MPI_COMM_WORLD);
        }
    }

    MPI_Finalize();
    return 0;
}
