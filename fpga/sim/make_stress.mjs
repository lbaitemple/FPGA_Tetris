// A made-up network that saturates and ties on purpose. Trained actors rarely do either.
import fs from 'node:fs';import {seeded} from '../../src/game.js';
const r=seeded(7),a=[33,8,8,5],w=n=>Array.from({length:n},()=>(r()-.5)*24),net={architecture:a,weights:[w(264),w(64),w(40)],biases:[w(8),w(8),w(5)]};
for(const [x,y] of [[1,3],[2,4]]){for(let i=0;i<8;i++)net.weights[2][y*8+i]=net.weights[2][x*8+i];net.biases[2][y]=net.biases[2][x]} // equal outputs 1=3, 2=4
fs.writeFileSync(process.argv[2],JSON.stringify({actor:net}));
