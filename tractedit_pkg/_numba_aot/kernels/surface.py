"""Spatial search kernels operating on flat index arrays."""

from math import sqrt

import numpy as np
from numba.extending import register_jitable


@register_jitable
def _priority(vertex, estimates, costs):
    return estimates[vertex], costs[vertex], vertex


def astar_step(vertices, offsets, indices, weights, end, costs, estimates,
               parents, heap, positions, size, budget):
    for _ in range(budget):
        vertex = heap[0]
        if vertex == end:
            return -1
        size -= 1
        last = heap[size]
        pos = 0
        while 2 * pos + 1 < size:
            child = 2 * pos + 1
            if (child + 1 < size and
                    _priority(heap[child + 1], estimates, costs) <
                    _priority(heap[child], estimates, costs)):
                child += 1
            if _priority(last, estimates, costs) <= _priority(heap[child], estimates, costs):
                break
            heap[pos] = heap[child]
            positions[heap[pos]] = pos
            pos = child
        heap[pos] = last
        positions[last] = pos
        positions[vertex] = -1
        for i in range(offsets[vertex], offsets[vertex + 1]):
            neighbor = indices[i]
            cost = costs[vertex] + weights[i]
            if cost >= costs[neighbor]:
                continue
            costs[neighbor] = cost
            parents[neighbor] = vertex
            dx = vertices[neighbor, 0] - vertices[end, 0]
            dy = vertices[neighbor, 1] - vertices[end, 1]
            dz = vertices[neighbor, 2] - vertices[end, 2]
            estimates[neighbor] = cost + sqrt(dx * dx + dy * dy + dz * dz)
            pos = positions[neighbor]
            if pos < 0:
                pos = size
                size += 1
            while pos:
                parent = (pos - 1) // 2
                if _priority(heap[parent], estimates, costs) <= _priority(neighbor, estimates, costs):
                    break
                heap[pos] = heap[parent]
                positions[heap[pos]] = pos
                pos = parent
            heap[pos] = neighbor
            positions[neighbor] = pos
        if size == 0:
            break
    return size


@register_jitable
def _overlaps(bounds, lower, upper):
    for axis in range(3):
        if bounds[axis] > upper[axis] or bounds[axis + 3] < lower[axis]:
            return False
    return True


def bvh_segments(points, epsilon, nodes, boxes, order, leaf_size, first, offsets, rows):
    """Emit complete segment lists. A single oversized list uses the VTK fallback."""
    stack = np.empty(64, dtype=np.int64)
    lower = np.empty(3)
    upper = np.empty(3)
    leaves = len(nodes) // 2
    count = 0
    for segment in range(first, len(points) - 1):
        for axis in range(3):
            p, q = points[segment, axis], points[segment + 1, axis]
            lower[axis] = min(p, q) - epsilon
            upper[axis] = max(p, q) + epsilon
        stack[0] = 1
        depth = 1
        while depth:
            depth -= 1
            node = stack[depth]
            if not _overlaps(nodes[node], lower, upper):
                continue
            if node < leaves:
                stack[depth] = 2 * node + 1
                stack[depth + 1] = 2 * node
                depth += 2
                continue
            begin = (node - leaves) * leaf_size
            for index in range(begin, min(begin + leaf_size, len(order))):
                row = order[index]
                if _overlaps(boxes[row, 6:], lower, upper):
                    if count == len(rows) or not _overlaps(boxes[row, :6], lower, upper):
                        if segment == first:
                            offsets[segment + 1] = -1
                            return segment + 1
                        return segment
                    rows[count] = row
                    count += 1
        offsets[segment + 1] = count
    return len(points) - 1


def register_surface_kernels(compiler):
    compiler.export("astar_step", "i8(f8[:,:],i8[:],i8[:],f8[:],i8,f8[:],"
                    "f8[:],i8[:],i8[:],i8[:],i8,i8)")(astar_step)
    compiler.export("bvh_segments", "i8(f8[:,:],f8,f8[:,:],f8[:,:],i8[:],"
                    "i8,i8,i8[:],i8[:])")(bvh_segments)
