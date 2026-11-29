'use strict';

importScripts('vendor/d3.min.js', 'graph-perspective.js');

let nodes;
let degreeInfo;
let communityIds;

self.onmessage = ({ data }) => {
  if (data.type === 'init') {
    nodes = data.nodes;
    degreeInfo = data.degreeInfo;
    communityIds = data.communityIds;
    return;
  }

  const { positions, options } = data;
  for (let i = 0; i < nodes.length; i++) {
    nodes[i].x = positions[i * 2];
    nodes[i].y = positions[i * 2 + 1];
  }

  self.postMessage(self.RNGraphPerspective.computePlanarOverlays(d3, nodes, degreeInfo, {
    ...options, communityIds,
  }));
};
