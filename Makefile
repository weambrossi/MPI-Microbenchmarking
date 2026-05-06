CC      = mpicc
CFLAGS  = -Wall -Wextra -O2 -std=c11
TARGET  = mpi_bench
SRC     = mpi_bench.c

all: $(TARGET)

$(TARGET): $(SRC)
	$(CC) $(CFLAGS) -o $@ $< -lm

clean:
	rm -f $(TARGET)

.PHONY: all clean
