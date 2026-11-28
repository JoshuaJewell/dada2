// CUDA implementation for taxonomy assignment
// Designed for memory-efficient processing with batching for GPUs with limited VRAM

#include <cuda_runtime.h>
#include <cuda.h>
#include <stdio.h>
#include <stddef.h>
#include <stdbool.h>

#define CUDA_CHECK(call) \
  do { \
    cudaError_t err = call; \
    if (err != cudaSuccess) { \
      fprintf(stderr, "CUDA error at %s:%d - %s\n", __FILE__, __LINE__, \
              cudaGetErrorString(err)); \
      return false; \
    } \
  } while(0)

// CUDA kernel: Compute genus scores for all sequence-genus pairs
// Each thread processes one sequence-genus pair
__global__ void compute_genus_scores_kernel(
    int *d_karrays,           // [nseq][max_arraylen] - query kmers
    int *d_arraylen,          // [nseq] - number of valid kmers per sequence
    float *d_lgk_probability, // [ngenus_batch][n_kmers] - reference probabilities
    float *d_scores,          // [nseq][ngenus_batch] - output scores
    int nseq,
    int ngenus_batch,
    int n_kmers,
    int max_arraylen
) {
    int seq_idx = blockIdx.x;
    int genus_idx = threadIdx.x + blockIdx.y * blockDim.x;

    if (seq_idx >= nseq || genus_idx >= ngenus_batch) return;

    int arraylen = d_arraylen[seq_idx];
    int *karray = &d_karrays[(size_t)seq_idx * max_arraylen];
    float *lgk_v = &d_lgk_probability[(size_t)genus_idx * n_kmers];

    float logp = 0.0f;

    // Sum log probabilities (inner loop - highly parallel on GPU)
    #pragma unroll 4
    for(int pos = 0; pos < arraylen; pos++) {
        int kmer = karray[pos];
        logp += lgk_v[kmer];
    }

    d_scores[(size_t)seq_idx * ngenus_batch + genus_idx] = logp;
}

// Number of leading taxonomic levels at which genera a and b agree (genusmat is [ngenus][nlevel])
__host__ __device__ static int shared_levels(const int *genusmat, int nlevel, int a, int b) {
    int l = 0;
    while (l < nlevel && genusmat[(size_t)a * nlevel + l] == genusmat[(size_t)b * nlevel + l]) l++;
    return l;
}

// CUDA kernel: Find best genus per sequence, and how far the genera tied for best agree
__global__ void find_best_genus_kernel(
    float *d_scores,      // [nseq][ngenus_batch]
    int *d_genusmat,      // [ngenus_batch][nlevel]
    int *d_best_genus,    // [nseq] - output: first genus with the best score
    float *d_best_logp,   // [nseq] - output best log probability
    int *d_best_depth,    // [nseq] - output: levels shared by all genera with that score
    int nseq,
    int ngenus_batch,
    int nlevel,
    int genus_offset      // Offset for this batch in global genus space
) {
    int seq_idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (seq_idx >= nseq) return;

    float *scores = &d_scores[(size_t)seq_idx * ngenus_batch];
    float max_logp = -1e30f;  // Very negative
    int first = -1;
    int depth = 0;

    // Find max score for this sequence across batch
    for(int g = 0; g < ngenus_batch; g++) {
        if (scores[g] > max_logp) {
            max_logp = scores[g];
            first = g;
            depth = nlevel;
        } else if (scores[g] == max_logp && first >= 0) {
            int d = shared_levels(d_genusmat, nlevel, first, g);
            if (d < depth) depth = d;
        }
    }

    // Batches are combined on the CPU side
    d_best_genus[seq_idx] = (first < 0) ? -1 : first + genus_offset;
    d_best_logp[seq_idx] = max_logp;
    d_best_depth[seq_idx] = depth;
}

// CUDA kernel: Bootstrap genus scoring
// Process all bootstrap iterations for all sequences on GPU
__global__ void compute_bootstrap_scores_kernel(
    int *d_bootarrays,        // [nseq][NBOOT][boot_arraylen] - bootstrap kmers
    int *d_boot_arraylen,     // [nseq] - bootstrap array lengths (arraylen/8)
    float *d_lgk_probability, // [ngenus_batch][n_kmers] - reference probabilities
    float *d_scores,          // [nseq][NBOOT][ngenus_batch] - output scores
    int nseq,
    int nboot,
    int ngenus_batch,
    int n_kmers,
    int max_boot_arraylen
) {
    int seq_idx = blockIdx.x;
    int boot_idx = blockIdx.y;
    int genus_idx = threadIdx.x + blockIdx.z * blockDim.x;

    if (seq_idx >= nseq || boot_idx >= nboot || genus_idx >= ngenus_batch) return;

    int arraylen = d_boot_arraylen[seq_idx];
    int *bootarray = &d_bootarrays[((size_t)seq_idx * nboot + boot_idx) * max_boot_arraylen];
    float *lgk_v = &d_lgk_probability[(size_t)genus_idx * n_kmers];

    float logp = 0.0f;

    #pragma unroll 4
    for(int pos = 0; pos < arraylen; pos++) {
        int kmer = bootarray[pos];
        logp += lgk_v[kmer];
    }

    d_scores[((size_t)seq_idx * nboot + boot_idx) * ngenus_batch + genus_idx] = logp;
}

// CUDA kernel: Find best genus for each bootstrap iteration, counting the genera tied for best and,
// at each level, how many of them agree with the sequence's call down to that level
__global__ void find_best_bootstrap_genus_kernel(
    float *d_scores,          // [nseq][NBOOT][ngenus_batch]
    int *d_genusmat,          // [ngenus_batch][nlevel]
    int *d_callmat,           // [nseq][nlevel] - taxonomy of each sequence's call
    int *d_boot_genus,        // [nseq][NBOOT] - output: first genus with the best score
    float *d_boot_logp,       // [nseq][NBOOT] - output bootstrap log probabilities
    int *d_boot_n,            // [nseq][NBOOT] - output: number of genera with that score
    int *d_boot_hits,         // [nseq][NBOOT][nlevel] - output
    int nseq,
    int nboot,
    int ngenus_batch,
    int nlevel,
    int genus_offset
) {
    int seq_idx = blockIdx.x;
    int boot_idx = threadIdx.x + blockIdx.y * blockDim.x;

    if (seq_idx >= nseq || boot_idx >= nboot) return;

    size_t out = (size_t)seq_idx * nboot + boot_idx;
    float *scores = &d_scores[out * ngenus_batch];
    float max_logp = -1e30f;
    int first = -1;

    for(int g = 0; g < ngenus_batch; g++) {
        if (scores[g] > max_logp) {
            max_logp = scores[g];
            first = g;
        }
    }

    int *hits = &d_boot_hits[out * nlevel];
    int *call = &d_callmat[(size_t)seq_idx * nlevel];
    int n = 0;
    for(int l = 0; l < nlevel; l++) hits[l] = 0;
    for(int g = 0; g < ngenus_batch; g++) {
        if (scores[g] != max_logp) continue;
        n++;
        for(int l = 0; l < nlevel; l++) {
            if (d_genusmat[(size_t)g * nlevel + l] != call[l]) break;
            hits[l]++;
        }
    }

    d_boot_genus[out] = (first < 0) ? -1 : first + genus_offset;
    d_boot_logp[out] = max_logp;
    d_boot_n[out] = n;
}

// Host function: Check if CUDA is available and get device info
extern "C" bool cuda_check_available(int *cuda_cores, size_t *vram_mb) {
    int device_count = 0;
    cudaError_t err = cudaGetDeviceCount(&device_count);

    if (err != cudaSuccess || device_count == 0) {
        return false;
    }

    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));

    *cuda_cores = prop.multiProcessorCount * 128; // Rough estimate
    *vram_mb = prop.totalGlobalMem / (1024 * 1024);

    return true;
}

// Host function: Process taxonomy assignment on GPU with memory-aware batching
extern "C" bool cuda_assign_taxonomy_batch(
    int *h_karrays,           // Host: [nseq][max_arraylen]
    int *h_arraylen,          // Host: [nseq]
    float *h_lgk_probability, // Host: [ngenus][n_kmers]
    int *h_genusmat,          // Host: [ngenus][nlevel]
    int *h_best_genus,        // Host: [nseq] - output
    float *h_best_logp,       // Host: [nseq] - output
    int *h_best_depth,        // Host: [nseq] - output
    int nseq,
    int ngenus,
    int n_kmers,
    int max_arraylen,
    int nlevel,
    size_t max_vram_mb
) {
    // Calculate memory requirements
    size_t query_mem = (size_t)nseq * max_arraylen * sizeof(int) + nseq * sizeof(int);
    size_t result_mem = (size_t)nseq * 2 * sizeof(int) + nseq * sizeof(float);
    size_t genus_per_batch_mem = (size_t)n_kmers * sizeof(float);

    // Reserve 500MB for CUDA overhead
    if (max_vram_mb <= 500) return false;
    size_t available_vram = (max_vram_mb - 500) * 1024 * 1024;
    size_t used_fixed = query_mem + result_mem;

    if (used_fixed >= available_vram) {
        fprintf(stderr, "Not enough VRAM for query data (%zu MB needed, %zu MB available)\n",
                used_fixed / (1024*1024), available_vram / (1024*1024));
        return false;
    }

    // Calculate how many genera we can fit in one batch
    // Need space for: genus data (ngenus * n_kmers * 4) + score matrix (nseq * ngenus * 4)
    size_t available_for_batch = available_vram - used_fixed;

    // Memory per genus: reference data + score column
    size_t mem_per_genus = (size_t)n_kmers * sizeof(float) + (size_t)nseq * sizeof(float) + (size_t)nlevel * sizeof(int);
    int ngenus_per_batch = (int)(available_for_batch / mem_per_genus);

    // Be conservative - use only 90% of calculated batch size to leave safety margin
    ngenus_per_batch = (ngenus_per_batch * 9) / 10;

    // Ensure minimum batch size
    if (ngenus_per_batch < 100) {
        fprintf(stderr, "VRAM too small for efficient batching (can only fit %d genera per batch)\n",
                ngenus_per_batch);
        if (ngenus_per_batch < 10) {
            fprintf(stderr, "VRAM insufficient for GPU acceleration\n");
            return false;
        }
    }

    size_t score_mem_per_batch = (size_t)nseq * ngenus_per_batch * sizeof(float);

    int nbatches = (ngenus + ngenus_per_batch - 1) / ngenus_per_batch;

    printf("CUDA taxonomy: Processing %d genera in %d batches (%d genera/batch)\n",
           ngenus, nbatches, ngenus_per_batch);
    printf("VRAM usage: Query data %.1f MB, Batch data %.1f MB, Total %.1f MB / %.1f MB available\n",
           (float)query_mem / (1024*1024),
           (float)(genus_per_batch_mem * ngenus_per_batch + score_mem_per_batch) / (1024*1024),
           (float)(used_fixed + genus_per_batch_mem * ngenus_per_batch + score_mem_per_batch) / (1024*1024),
           (float)available_vram / (1024*1024));

    // Allocate device memory for query data (stays on GPU for all batches)
    int *d_karrays, *d_arraylen;
    CUDA_CHECK(cudaMalloc(&d_karrays, (size_t)nseq * max_arraylen * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_arraylen, nseq * sizeof(int)));
    CUDA_CHECK(cudaMemcpy(d_karrays, h_karrays, (size_t)nseq * max_arraylen * sizeof(int), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_arraylen, h_arraylen, nseq * sizeof(int), cudaMemcpyHostToDevice));

    // Allocate device memory for batch processing
    float *d_lgk_batch;
    float *d_scores;
    int *d_best_genus;
    float *d_best_logp;
    int *d_best_depth;
    int *d_genusmat;

    CUDA_CHECK(cudaMalloc(&d_lgk_batch, (size_t)ngenus_per_batch * n_kmers * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_scores, (size_t)nseq * ngenus_per_batch * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_best_genus, nseq * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_best_logp, nseq * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_best_depth, nseq * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_genusmat, (size_t)ngenus_per_batch * nlevel * sizeof(int)));

    // Initialize best results with very negative values
    float init_logp = -1e30f;
    int init_genus = -1;
    float *h_batch_logp = (float*)malloc(nseq * sizeof(float));
    int *h_batch_genus = (int*)malloc(nseq * sizeof(int));
    int *h_batch_depth = (int*)malloc(nseq * sizeof(int));
    for(int i = 0; i < nseq; i++) {
        h_best_logp[i] = init_logp;
        h_best_genus[i] = init_genus;
        h_best_depth[i] = 0;
    }

    // Process each batch
    for(int batch = 0; batch < nbatches; batch++) {
        int genus_start = batch * ngenus_per_batch;
        int genus_end = (batch + 1) * ngenus_per_batch;
        if (genus_end > ngenus) genus_end = ngenus;
        int ngenus_this_batch = genus_end - genus_start;

        // Copy this batch of genera to GPU
        size_t batch_bytes = (size_t)ngenus_this_batch * n_kmers * sizeof(float);
        CUDA_CHECK(cudaMemcpy(d_lgk_batch,
                             &h_lgk_probability[(size_t)genus_start * n_kmers],
                             batch_bytes,
                             cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_genusmat, &h_genusmat[(size_t)genus_start * nlevel],
                             (size_t)ngenus_this_batch * nlevel * sizeof(int), cudaMemcpyHostToDevice));

        // Launch kernel: compute scores
        dim3 blocks(nseq, (ngenus_this_batch + 255) / 256);
        dim3 threads(256, 1);

        compute_genus_scores_kernel<<<blocks, threads>>>(
            d_karrays, d_arraylen, d_lgk_batch, d_scores,
            nseq, ngenus_this_batch, n_kmers, max_arraylen
        );
        CUDA_CHECK(cudaGetLastError());

        // Launch kernel: find best in this batch
        int threads_per_block = 256;
        int blocks_needed = (nseq + threads_per_block - 1) / threads_per_block;

        find_best_genus_kernel<<<blocks_needed, threads_per_block>>>(
            d_scores, d_genusmat, d_best_genus, d_best_logp, d_best_depth,
            nseq, ngenus_this_batch, nlevel, genus_start
        );
        CUDA_CHECK(cudaGetLastError());

        // Copy batch results back
        CUDA_CHECK(cudaMemcpy(h_batch_genus, d_best_genus, nseq * sizeof(int), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_batch_logp, d_best_logp, nseq * sizeof(float), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_batch_depth, d_best_depth, nseq * sizeof(int), cudaMemcpyDeviceToHost));

        // Update global best
        for(int i = 0; i < nseq; i++) {
            if (h_batch_logp[i] > h_best_logp[i]) {
                h_best_logp[i] = h_batch_logp[i];
                h_best_genus[i] = h_batch_genus[i];
                h_best_depth[i] = h_batch_depth[i];
            } else if (h_batch_logp[i] == h_best_logp[i] && h_batch_genus[i] >= 0 && h_best_genus[i] >= 0) {
                // Tie across batches: shared within each, and between their first genera
                int d = shared_levels(h_genusmat, nlevel, h_best_genus[i], h_batch_genus[i]);
                if (h_batch_depth[i] < d) d = h_batch_depth[i];
                if (d < h_best_depth[i]) h_best_depth[i] = d;
            }
        }

        if ((batch + 1) % 5 == 0 || batch == nbatches - 1) {
            printf("  Processed batch %d/%d (%.1f%% complete)\n",
                   batch + 1, nbatches, 100.0f * (batch + 1) / nbatches);
        }
    }

    // Cleanup
    free(h_batch_logp);
    free(h_batch_genus);
    free(h_batch_depth);
    cudaFree(d_best_depth);
    cudaFree(d_genusmat);
    cudaFree(d_karrays);
    cudaFree(d_arraylen);
    cudaFree(d_lgk_batch);
    cudaFree(d_scores);
    cudaFree(d_best_genus);
    cudaFree(d_best_logp);

    return true;
}

// Host function: GPU-accelerated bootstrap evaluation
extern "C" bool cuda_assign_taxonomy_bootstrap(
    int *h_bootarrays,        // Host: [nseq][NBOOT][max_boot_arraylen]
    int *h_boot_arraylen,     // Host: [nseq]
    float *h_lgk_probability, // Host: [ngenus][n_kmers]
    int *h_genusmat,          // Host: [ngenus][nlevel]
    int *h_callmat,           // Host: [nseq][nlevel]
    int *h_boot_genus,        // Host: [nseq][NBOOT] - output
    int *h_boot_n,            // Host: [nseq][NBOOT] - output: genera tied for best
    int *h_boot_hits,         // Host: [nseq][NBOOT][nlevel] - output
    int nseq,
    int nboot,
    int ngenus,
    int n_kmers,
    int max_boot_arraylen,
    int nlevel,
    size_t max_vram_mb
) {
    // Calculate memory requirements
    size_t boot_data_mem = (size_t)nseq * nboot * max_boot_arraylen * sizeof(int);
    size_t boot_len_mem = (size_t)nseq * sizeof(int);
    size_t call_mem = (size_t)nseq * nlevel * sizeof(int);
    size_t result_mem = (size_t)nseq * nboot * (3 + nlevel) * sizeof(int) + (size_t)nseq * nboot * sizeof(float);

    // Reserve 500MB for CUDA overhead
    if (max_vram_mb <= 500) return false;
    size_t available_vram = (max_vram_mb - 500) * 1024 * 1024;
    size_t used_fixed = boot_data_mem + boot_len_mem + call_mem + result_mem;

    if (used_fixed >= available_vram) {
        fprintf(stderr, "Not enough VRAM for bootstrap data\n");
        return false;
    }

    // Calculate batch size
    size_t available_for_batch = available_vram - used_fixed;
    size_t mem_per_genus = (size_t)n_kmers * sizeof(float) +
                           (size_t)nseq * nboot * sizeof(float) + // score matrix
                           (size_t)nlevel * sizeof(int);
    int ngenus_per_batch = (int)(available_for_batch / mem_per_genus);
    ngenus_per_batch = (ngenus_per_batch * 9) / 10; // 90% safety margin

    if (ngenus_per_batch < 100) {
        fprintf(stderr, "VRAM too small for bootstrap batching\n");
        return false;
    }

    int nbatches = (ngenus + ngenus_per_batch - 1) / ngenus_per_batch;

    printf("CUDA bootstrap: Processing %d iterations across %d genera in %d batches\n",
           nboot, ngenus, nbatches);

    // Allocate device memory for bootstrap data (stays on GPU for all batches)
    int *d_bootarrays, *d_boot_arraylen;
    CUDA_CHECK(cudaMalloc(&d_bootarrays, boot_data_mem));
    CUDA_CHECK(cudaMalloc(&d_boot_arraylen, boot_len_mem));
    CUDA_CHECK(cudaMemcpy(d_bootarrays, h_bootarrays, boot_data_mem, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_boot_arraylen, h_boot_arraylen, boot_len_mem, cudaMemcpyHostToDevice));

    // Allocate device memory for batch processing
    float *d_lgk_batch;
    float *d_scores;
    int *d_batch_genus;
    float *d_batch_logp;
    int *d_batch_n;
    int *d_batch_hits;
    int *d_genusmat;
    int *d_callmat;

    CUDA_CHECK(cudaMalloc(&d_lgk_batch, (size_t)ngenus_per_batch * n_kmers * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_scores, (size_t)nseq * nboot * ngenus_per_batch * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_batch_genus, nseq * nboot * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_batch_logp, nseq * nboot * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_batch_n, (size_t)nseq * nboot * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_batch_hits, (size_t)nseq * nboot * nlevel * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_genusmat, (size_t)ngenus_per_batch * nlevel * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_callmat, call_mem));
    CUDA_CHECK(cudaMemcpy(d_callmat, h_callmat, call_mem, cudaMemcpyHostToDevice));

    // Allocate and initialize result tracking arrays
    int *h_batch_genus = (int*)malloc(nseq * nboot * sizeof(int));
    float *h_batch_logp = (float*)malloc(nseq * nboot * sizeof(float));
    float *h_best_logp = (float*)malloc(nseq * nboot * sizeof(float));
    int *h_batch_n = (int*)malloc((size_t)nseq * nboot * sizeof(int));
    int *h_batch_hits = (int*)malloc((size_t)nseq * nboot * nlevel * sizeof(int));

    // Initialize best results with very negative values
    for(int i = 0; i < nseq * nboot; i++) {
        h_boot_genus[i] = -1;
        h_best_logp[i] = -1e30f;
        h_boot_n[i] = 0;
    }
    for(size_t i = 0; i < (size_t)nseq * nboot * nlevel; i++) {
        h_boot_hits[i] = 0;
    }

    // Process each batch
    for(int batch = 0; batch < nbatches; batch++) {
        int genus_start = batch * ngenus_per_batch;
        int genus_end = (batch + 1) * ngenus_per_batch;
        if (genus_end > ngenus) genus_end = ngenus;
        int ngenus_this_batch = genus_end - genus_start;

        // Copy this batch of genera to GPU
        size_t batch_bytes = (size_t)ngenus_this_batch * n_kmers * sizeof(float);
        CUDA_CHECK(cudaMemcpy(d_lgk_batch,
                             &h_lgk_probability[(size_t)genus_start * n_kmers],
                             batch_bytes,
                             cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_genusmat, &h_genusmat[(size_t)genus_start * nlevel],
                             (size_t)ngenus_this_batch * nlevel * sizeof(int), cudaMemcpyHostToDevice));

        // Launch bootstrap scoring kernel
        dim3 blocks_score(nseq, nboot, (ngenus_this_batch + 255) / 256);
        dim3 threads_score(256, 1, 1);

        compute_bootstrap_scores_kernel<<<blocks_score, threads_score>>>(
            d_bootarrays, d_boot_arraylen, d_lgk_batch, d_scores,
            nseq, nboot, ngenus_this_batch, n_kmers, max_boot_arraylen
        );
        CUDA_CHECK(cudaGetLastError());

        // Find best genus for each bootstrap iteration
        dim3 blocks_best(nseq, (nboot + 255) / 256);
        dim3 threads_best(256);

        find_best_bootstrap_genus_kernel<<<blocks_best, threads_best>>>(
            d_scores, d_genusmat, d_callmat, d_batch_genus, d_batch_logp, d_batch_n, d_batch_hits,
            nseq, nboot, ngenus_this_batch, nlevel, genus_start
        );
        CUDA_CHECK(cudaGetLastError());

        // Copy batch results back
        CUDA_CHECK(cudaMemcpy(h_batch_genus, d_batch_genus,
                             nseq * nboot * sizeof(int), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_batch_logp, d_batch_logp,
                             nseq * nboot * sizeof(float), cudaMemcpyDeviceToHost));

        CUDA_CHECK(cudaMemcpy(h_batch_n, d_batch_n,
                             (size_t)nseq * nboot * sizeof(int), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_batch_hits, d_batch_hits,
                             (size_t)nseq * nboot * nlevel * sizeof(int), cudaMemcpyDeviceToHost));

        // Update global best (compare across batches); ties across batches add up
        for(int i = 0; i < nseq * nboot; i++) {
            if (h_batch_logp[i] > h_best_logp[i]) {
                h_best_logp[i] = h_batch_logp[i];
                h_boot_genus[i] = h_batch_genus[i];
                h_boot_n[i] = h_batch_n[i];
                for(int l = 0; l < nlevel; l++) {
                    h_boot_hits[(size_t)i * nlevel + l] = h_batch_hits[(size_t)i * nlevel + l];
                }
            } else if (h_batch_logp[i] == h_best_logp[i]) {
                h_boot_n[i] += h_batch_n[i];
                for(int l = 0; l < nlevel; l++) {
                    h_boot_hits[(size_t)i * nlevel + l] += h_batch_hits[(size_t)i * nlevel + l];
                }
            }
        }

        if ((batch + 1) % 5 == 0 || batch == nbatches - 1) {
            printf("  Bootstrap batch %d/%d (%.1f%% complete)\n",
                   batch + 1, nbatches, 100.0f * (batch + 1) / nbatches);
        }
    }

    // Cleanup
    free(h_batch_genus);
    free(h_batch_logp);
    free(h_best_logp);
    free(h_batch_n);
    free(h_batch_hits);
    cudaFree(d_batch_n);
    cudaFree(d_batch_hits);
    cudaFree(d_genusmat);
    cudaFree(d_callmat);
    cudaFree(d_bootarrays);
    cudaFree(d_boot_arraylen);
    cudaFree(d_lgk_batch);
    cudaFree(d_scores);
    cudaFree(d_batch_genus);
    cudaFree(d_batch_logp);

    return true;
}
