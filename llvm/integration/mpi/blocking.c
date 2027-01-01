#include <mpi.h>
#include <stdio.h>

__attribute__((noinline)) int ping_pong(int rank) {
    int value = 7;
    MPI_Status status;
    if (rank == 0) {
        MPI_Send(&value, 1, MPI_INT, 1, 10, MPI_COMM_WORLD);
        MPI_Recv(&value, 1, MPI_INT, 1, 11, MPI_COMM_WORLD, &status);
    } else {
        MPI_Recv(&value, 1, MPI_INT, 0, 10, MPI_COMM_WORLD, &status);
        value += 5;
        MPI_Send(&value, 1, MPI_INT, 0, 11, MPI_COMM_WORLD);
    }
    return value + status.MPI_TAG;
}

__attribute__((noinline)) int halo(int rank, int seed, int n) {
    int a[34] = {0};
    for (int i = 1; i <= n; ++i) {
        a[i] = seed + rank * i;
    }
    for (int step = 0; step < 3; ++step) {
        MPI_Sendrecv(&a[n], 1, MPI_INT, 1 - rank, 20, a, 1, MPI_INT, 1 - rank, 20, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
        MPI_Sendrecv(
            &a[1], 1, MPI_INT, 1 - rank, 21, &a[n + 1], 1, MPI_INT, 1 - rank, 21, MPI_COMM_WORLD, MPI_STATUS_IGNORE
        );
        a[1] += a[0];
        a[n] += a[n + 1];
    }
    int sum = 0;
    for (int i = 1; i <= n; ++i) {
        sum += a[i];
    }
    return sum;
}

__attribute__((noinline)) int collectives(int rank, int seed) {
    MPI_Bcast(&seed, 1, MPI_INT, 0, MPI_COMM_WORLD);
    int total = halo(rank, seed, 32);
    MPI_Barrier(MPI_COMM_WORLD);
    MPI_Allreduce(MPI_IN_PLACE, &total, 1, MPI_INT, MPI_SUM, MPI_COMM_WORLD);
    int result = 0;
    MPI_Reduce(&total, &result, 1, MPI_INT, MPI_SUM, 0, MPI_COMM_WORLD);
    return result;
}

// A derived datatype writes two elements, leaving the middle element intact.
__attribute__((noinline)) int sparse_exchange(int rank, MPI_Datatype pair) {
    int send[3] = {rank, 0, rank + 10};
    int recv[3] = {0, 99, 0};
    MPI_Sendrecv(send, 1, pair, 1 - rank, 30, recv, 1, pair, 1 - rank, 30, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
    return recv[0] == 1 - rank && recv[1] == 99 && recv[2] == 11 - rank;
}

int main(int argc, char** argv) {
    MPI_Init(&argc, &argv);
    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    if (size != 2) {
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
    MPI_Datatype pair;
    MPI_Type_vector(2, 1, 2, MPI_INT, &pair);
    MPI_Type_commit(&pair);
    if (!sparse_exchange(rank, pair)) {
        MPI_Abort(MPI_COMM_WORLD, 2);
    }
    MPI_Type_free(&pair);
    int seed = ping_pong(rank);
    int result = collectives(rank, seed);
    if (!rank) {
        printf("sum=%d\n", result);
    }
    MPI_Finalize();
    return 0;
}
