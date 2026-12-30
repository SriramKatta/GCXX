/*
 * SPDX-FileCopyrightText: Copyright (c) 2020 NVIDIA CORPORATION & AFFILIATES.
 * All rights reserved. SPDX-License-Identifier: Apache-2.0
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */


#include <cstdio>
#include <cstdlib>

#include <gcxx/api.hpp>
#include <gcxx/blas_api.hpp>

using data_type = double;

static void print_vector(std::size_t n, const data_type* x) {
  for (std::size_t i = 0; i < n; ++i) {
    printf("%6.1f\n", x[i]);
  }
}

// row-major
static void print_matrix(int m, int n, const data_type* A, int lda) {
  for (int i = 0; i < m; ++i) {
    for (int j = 0; j < n; ++j) {
      printf("%6.1f ", A[i * lda + j]);
    }
    printf("\n");
  }
}

int main() {

  auto devhand = gcxx::Device::get();

  const int m   = 2;
  const int n   = 2;
  const int lda = m;

  /*
   *   A = | 1.0 2.0 |
   *       | 3.0 4.0 |
   *   x = | 5.0 6.0 |
   */

  const data_type alpha = 1.0;
  const data_type beta  = 0.0;

  /* step 1: create cublas handle, bind a stream */
  gcxx::blas::BlasHandle cublasH;
  gcxx::Stream stream(gcxx::flags::streamType::NoSyncWithNull);
  cublasH.setStream(stream);

  /* pinned memory is host accessible and gives faster transfers */
  auto host_resource = gcxx::pinned_default_memory_pool();

  gcxx::host_buffer<data_type> A(stream, host_resource, {1.0, 2.0, 3.0, 4.0});
  gcxx::host_buffer<data_type> x(stream, host_resource, {5.0, 6.0});
  gcxx::host_buffer<data_type> y(stream, host_resource,
                                 static_cast<std::size_t>(m));

  /* the initializer-list copies are stream ordered: wait before reading */
  stream.sync();

  printf("A\n");
  print_matrix(m, n, A.data(), lda);
  printf("=====\n");

  printf("x\n");
  print_vector(x.size(), x.data());
  printf("=====\n");


  /* step 2: allocate and copy data to device */
  auto sync_resource = gcxx::device_default_memory_pool(devhand);

  gcxx::uninit_device_buffer<data_type> d_A(stream, sync_resource, A.size());
  gcxx::uninit_device_buffer<data_type> d_x(stream, sync_resource, x.size());
  gcxx::uninit_device_buffer<data_type> d_y(stream, sync_resource, y.size());

  gcxx::Copy(stream, d_A, A);
  gcxx::Copy(stream, d_x, x);

  /* step 3: compute y = alpha * A * x + beta * y */
  auto A_view = gcxx::make_mdspan<gcxx::device_accessor>(d_A, m, n);
  auto x_view = gcxx::make_mdspan<gcxx::device_accessor>(d_x, n);
  auto y_view = gcxx::make_mdspan<gcxx::device_accessor>(d_y, m);

  gcxx::blas::matrix_vector_product(cublasH, gcxx::blas::scaled(alpha, A_view),
                                    x_view, gcxx::blas::scaled(beta, y_view),
                                    y_view);

  /* step 4: copy data to host */
  gcxx::Copy(stream, y, d_y);

  stream.sync();

  /*
   *   y = | 17.0 39.0 |
   */

  printf("y\n");
  print_vector(y.size(), y.data());
  printf("=====\n");

  /* free resources automatically at end of scope */

  return EXIT_SUCCESS;
}