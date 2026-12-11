// A chain of insert_slices stored whole must keep every slice. IREE's
// FoldInsertSliceWithTensorStoreOp used to keep only the last insert (it
// dropped the destination), and the earlier slices' values were lost; local
// patch 0005 split the chain into one store per slice. Upstream
// (iree-org/iree#24266, #24276, in IREE v3.14) folds only into an undefined or
// identical destination, so the chain is stored whole, unfolded: patch 0005 is
// dropped and this guard checks upstream's form.
// RUN: iree-opt --split-input-file --pass-pipeline="builtin.module(util.func(iree-dispatch-creation-convert-tensor-to-flow))" %s | FileCheck %s

// CHECK-LABEL: util.func public @insert_chain
//       CHECK:   flow.dispatch.workgroups
//       CHECK:     %[[VA:.+]] = iree_tensor_ext.dispatch.tensor.load %{{.+}}, offsets = [0]
//       CHECK:     %[[VB:.+]] = iree_tensor_ext.dispatch.tensor.load %{{.+}}, offsets = [0]
//       CHECK:     %[[E:.+]] = tensor.empty() : tensor<2x4xf32>
//       CHECK:     %[[R0:.+]] = tensor.insert_slice %[[VA]] into %[[E]][0, 0] [1, 4]
//       CHECK:     %[[R1:.+]] = tensor.insert_slice %[[VB]] into %[[R0]][1, 0] [1, 4]
//       CHECK:     iree_tensor_ext.dispatch.tensor.store %[[R1]], %{{.+}}, offsets = [0, 0], sizes = [2, 4]
//   CHECK-NOT:     iree_tensor_ext.dispatch.tensor.store
util.func public @insert_chain(%a: tensor<4xf32>, %b: tensor<4xf32>) -> tensor<2x4xf32> {
  %0 = flow.dispatch.workgroups(%a, %b) : (tensor<4xf32>, tensor<4xf32>) -> tensor<2x4xf32> =
      (%ia: !iree_tensor_ext.dispatch.tensor<readonly:tensor<4xf32>>, %ib: !iree_tensor_ext.dispatch.tensor<readonly:tensor<4xf32>>,
       %out: !iree_tensor_ext.dispatch.tensor<writeonly:tensor<2x4xf32>>) {
    %va = iree_tensor_ext.dispatch.tensor.load %ia, offsets = [0], sizes = [4], strides = [1]
        : !iree_tensor_ext.dispatch.tensor<readonly:tensor<4xf32>> -> tensor<4xf32>
    %vb = iree_tensor_ext.dispatch.tensor.load %ib, offsets = [0], sizes = [4], strides = [1]
        : !iree_tensor_ext.dispatch.tensor<readonly:tensor<4xf32>> -> tensor<4xf32>
    %e = tensor.empty() : tensor<2x4xf32>
    %r0 = tensor.insert_slice %va into %e[0, 0] [1, 4] [1, 1] : tensor<4xf32> into tensor<2x4xf32>
    %r1 = tensor.insert_slice %vb into %r0[1, 0] [1, 4] [1, 1] : tensor<4xf32> into tensor<2x4xf32>
    iree_tensor_ext.dispatch.tensor.store %r1, %out, offsets = [0, 0], sizes = [2, 4], strides = [1, 1]
        : tensor<2x4xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<2x4xf32>>
    flow.return
  }
  util.return %0 : tensor<2x4xf32>
}
