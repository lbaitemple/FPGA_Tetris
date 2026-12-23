import assert from 'node:assert/strict';
import {SerialController,encodeObservations,SERIAL} from './serial.js';
import * as game from './game.js';
function makeDevice(onWrite=()=>{}){
  let controller,opened=false,closed=false,packets=[];
  const port={
    readable:new ReadableStream({start(c){controller=c}}),
    writable:new WritableStream({write(data){const text=new TextDecoder().decode(data);packets.push(text);onWrite(text,controller)}}),
    async open(options){assert.deepEqual(options,SERIAL);opened=true},
    async close(){closed=true}
  };
  return {api:{requestPort:async()=>port},port,packets,send:s=>controller.enqueue(new TextEncoder().encode(s)),opened:()=>opened,closed:()=>closed};
}
const e=game.create(),q=game.uartObs(e);
assert.equal(q.length,33);assert.deepEqual(q.map(n=>n/255),game.obs(e));assert.equal(q.slice(0,7).reduce((a,b)=>a+b),255);
assert.equal(encodeObservations(q),q.join(',')+'\n');
assert.throws(()=>encodeObservations([0]));assert.throws(()=>encodeObservations(Array(33).fill(256)));
{
  const d=makeDevice(),s=new SerialController(()=>{},100);
  await s.connect(d.api);assert.equal(s.state,'connected');assert(d.opened());
  const reply=s.request(q);assert.equal(s.ready,false);
  await assert.rejects(s.request(q),/not ready/);
  d.send('bad\n9\n');d.send('3\r');d.send('\n0\n');
  assert.equal(await reply,3);assert.equal(s.rx,1);assert.equal(s.invalid,3);assert.equal(s.tx,1);
  assert.equal(d.packets[0],encodeObservations(q));assert(s.ready);
  const second=s.request(q);d.send('4\n');assert.equal(await second,4);
  await s.disconnect();assert.equal(s.state,'disconnected');assert(d.closed());
}
{
  const d=makeDevice(),s=new SerialController(()=>{},20);await s.connect(d.api);
  await assert.rejects(s.request(q),/No valid FPGA reply/);
  assert.equal(s.state,'fault');assert.equal(s.ready,false);await assert.rejects(s.request(q),/not ready/);
  await s.disconnect();assert.equal(s.state,'disconnected');
}
{
  const d=makeDevice(),s=new SerialController(()=>{},1000);await s.connect(d.api);
  const pending=s.request(q);const rejected=assert.rejects(pending,/Serial disconnected/);
  await s.disconnect();await rejected;assert.equal(s.state,'disconnected');
}
{
  const s=new SerialController();await assert.rejects(s.connect({requestPort:async()=>{throw new Error('cancelled')}}),/cancelled/);assert.equal(s.state,'disconnected');
}
console.log('UART packet, reply framing, one-flight, timeout, disconnect, and canceled connection tests passed');
