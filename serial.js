// Browser-side UART transport. Deliberately matches the Pong lab's ASCII framing.
export const SERIAL = Object.freeze({baudRate:115200,dataBits:8,stopBits:1,parity:'none',flowControl:'none'});
export const TIMEOUT_MS=200;
export function encodeObservations(bytes){
  if(!Array.isArray(bytes)||bytes.length!==33||bytes.some(n=>!Number.isInteger(n)||n<0||n>255))throw new Error('Expected exactly 33 unsigned bytes');
  return bytes.join(',')+'\n';
}
export class SerialController{
  constructor(onChange=()=>{},timeout=TIMEOUT_MS){
    this.onChange=onChange;this.timeout=timeout;this.state='disconnected';this.message='Serial disconnected';
    this.tx=0;this.rx=0;this.invalid=0;this.lastTx='';this.lastRx='';this.pending=null;this.line='';this.overflow=false;
  }
  notify(){this.onChange(this)}
  get ready(){return this.state==='connected'&&!this.pending}
  setState(state,message){this.state=state;this.message=message;this.notify()}
  async connect(api=globalThis.navigator?.serial){
    if(this.state!=='disconnected')return;
    if(!api)throw new Error('Web Serial is unavailable. Use desktop Chrome or Edge on HTTPS or localhost.');
    this.setState('connecting','Choose your USB-UART adapter…');
    try{
      this.port=await api.requestPort();
      await this.port.open(SERIAL);
      this.reader=this.port.readable.getReader();
      this.writer=this.port.writable.getWriter();
      this.tx=0;this.rx=0;this.invalid=0;this.lastTx='';this.lastRx='';this.line='';this.overflow=false;
      this.setState('connected','Serial connected');
      this.readTask=this.readLoop(this.reader);
    }catch(err){
      await this.cleanup();
      this.setState('disconnected','Serial disconnected');
      throw err;
    }
  }
  async readLoop(reader){
    try{
      while(this.state==='connected'){
        const {value,done}=await reader.read();
        if(done){if(this.state==='connected')this.fail('Serial device disconnected. Reconnect to continue.');break}
        if(value)this.receive(value);
      }
    }catch(err){
      if(this.state==='connected')this.fail('Serial read failed: '+err.message);
    }
  }
  receive(bytes){
    for(const byte of bytes){
      if(byte===10){
        const line=this.line.endsWith('\r')?this.line.slice(0,-1):this.line;
        const valid=!this.overflow&&/^[0-4]$/.test(line);
        this.line='';this.overflow=false;
        if(!valid||!this.pending||this.state!=='connected'){
          this.invalid++;this.notify();continue;
        }
        const p=this.pending;
        this.pending=null;clearTimeout(p.timer);
        this.rx++;this.lastRx=line;this.notify();p.resolve(Number(line));
      }else if(!this.overflow){
        if(this.line.length>=16){this.overflow=true;this.line=''}
        else this.line+=String.fromCharCode(byte);
      }
    }
  }
  request(bytes){
    if(!this.ready)return Promise.reject(new Error('Serial not ready'));
    const packet=encodeObservations(bytes);
    return new Promise((resolve,reject)=>{
      const p={resolve,reject,timer:setTimeout(()=>this.fail('No valid FPGA reply within '+this.timeout+' ms. Disconnect and reconnect.'),this.timeout)};
      this.pending=p;this.tx++;this.lastTx=packet.trimEnd();this.notify();
      try{Promise.resolve(this.writer.write(new TextEncoder().encode(packet))).catch(err=>{if(this.state==='connected')this.fail('Serial write failed: '+err.message)})}
      catch(err){this.fail('Serial write failed: '+err.message)}
    });
  }
  rejectPending(message){
    if(this.pending){const p=this.pending;this.pending=null;clearTimeout(p.timer);p.reject(new Error(message))}
  }
  fail(message){
    if(this.state!=='connected')return;
    this.rejectPending(message);this.setState('fault',message);
  }
  async cleanup(){
    // Cancelling/aborting streams releases any outstanding USB I/O. No new request during cleanup.
    if(this.reader){try{await this.reader.cancel()}catch{}}
    if(this.writer){try{await this.writer.abort()}catch{}}
    if(this.readTask){try{await this.readTask}catch{}}
    if(this.reader){try{this.reader.releaseLock()}catch{}}
    if(this.writer){try{this.writer.releaseLock()}catch{}}
    this.reader=null;this.writer=null;this.readTask=null;
    const port=this.port;this.port=null;
    if(port){try{await port.close()}catch{}}
  }
  async disconnect(){
    if(this.state==='disconnected'||this.state==='connecting'||this.state==='disconnecting')return;
    this.rejectPending('Serial disconnected');
    this.setState('disconnecting','Disconnecting…');
    await this.cleanup();
    this.setState('disconnected','Serial disconnected');
  }
}
