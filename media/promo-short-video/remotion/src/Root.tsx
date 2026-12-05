import React from 'react';
import { Composition, Still } from 'remotion';
import timelineData from './timeline.json';
import { PromoShort } from './PromoShort';
import { PromoCover } from './PromoCover';
import '@fontsource/noto-sans-sc/700.css';
import '@fontsource/noto-sans-sc/900.css';
import '@fontsource/jetbrains-mono/700.css';

const TL = timelineData as {
  fps: number;
  width: number;
  height: number;
  total_duration: number;
  total_frames: number;
};

export const RemotionRoot: React.FC = () => {
  return (
    <>
      <Composition
        id="PromoShort"
        component={PromoShort}
        fps={TL.fps}
        width={TL.width}
        height={TL.height}
        durationInFrames={Math.max(1, TL.total_frames)}
      />
      <Still
        id="PromoCover"
        component={PromoCover}
        width={TL.width}
        height={TL.height}
      />
    </>
  );
};
