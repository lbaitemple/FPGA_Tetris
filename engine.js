// Pure simulation and UART format; reusable in automated tests.
export const W=640,H=360,PH=70,BR=6,STEP=1/50,PERIOD=20;
export const ACTIONS=['UP','STAY','DOWN'];
export const clamp=(v,a,b)=>Math.max(a,Math.min(b,v));
export class Game{
  constructor(random=Math.random){this.random=random;this.score=[0,0];this.speedScale=1;this.serve();}
  serve(){
    const r=this.random,angle=r()*1.3-.65,dir=r()<.5?-1:1;
    this.ball={x:W*(.35+r()*.3),y:H*(.2+r()*.6),vx:dir*220*Math.cos(angle),vy:220*Math.sin(angle)};
    this.left=this.right=(H-PH)/2;this.rally=0;this.action=1;
  }
  reset(){this.score=[0,0];this.serve();}
  setSpeedScale(value){if(Number.isFinite(value))this.speedScale=clamp(value,.5,3);return this.speedScale;}
  observations(){const b=this.ball;return [b.x,b.y,b.vx*this.speedScale,b.vy*this.speedScale,this.right];}
  packet(){return encode(this.observations());}
  baseline(){const error=this.ball.y-PH/2-this.right;return error<-7?0:error>7?2:1;}
  // Player 1: a rule-based opponent, tracking an incoming ball and recentring otherwise.
  computerLeft(){const target=this.ball.vx<0?this.ball.y-PH/2:(H-PH)/2;
    const error=target-this.left;return error<-9?0:error>9?2:1;}

  step(leftAction,rightAction){
    const b=this.ball;
    this.action=rightAction;
    this.left=clamp(this.left+(leftAction-1)*180*STEP,0,H-PH);
    this.right=clamp(this.right+(rightAction-1)*240*STEP,0,H-PH);
    // Only the ball is sped up. Subdivide motion above 1× to preserve collision accuracy.
    const parts=Math.ceil(this.speedScale),dt=STEP*this.speedScale/parts;
    for(let i=0;i<parts;i++){
    const oldX=b.x;b.x+=b.vx*dt;b.y+=b.vy*dt;
    if(b.y<BR){b.y=2*BR-b.y;b.vy=Math.abs(b.vy);}
    if(b.y>H-BR){b.y=2*(H-BR)-b.y;b.vy=-Math.abs(b.vy);}
    if(b.vx<0&&oldX-BR>=30&&b.x-BR<=30&&b.y+BR>=this.left&&b.y-BR<=this.left+PH){
      b.x=30+BR;b.vx=Math.abs(b.vx);b.vy=clamp(b.vy+(b.y-this.left-PH/2)*2,-290,290);this.rally++;
    }
    if(b.vx>0&&oldX+BR<=610&&b.x+BR>=610&&b.y+BR>=this.right&&b.y-BR<=this.right+PH){
      b.x=610-BR;b.vx=-Math.abs(b.vx);b.vy=clamp(b.vy+(b.y-this.right-PH/2)*2,-290,290);this.rally++;
    }
    if(b.x<-BR){this.score[1]++;this.serve();break;}
    if(b.x>W+BR){this.score[0]++;this.serve();break;}
    }
  }
}
export const RANGES=[[0,W],[0,H],[-300,300],[-300,300],[0,H-PH]];
export function quant(v,min,max){return Math.round(255*clamp((v-min)/(max-min),0,1));}
export function encode(observations){return observations.map((v,i)=>quant(v,...RANGES[i])).join(',')+'\n';}
export class ReplyParser{
  constructor(){this.buffer='';this.overflow=false;}
  push(chunk){
    const out=[];
    for(const c of chunk){
      if(c==='\n'){
        const line=this.buffer.endsWith('\r')?this.buffer.slice(0,-1):this.buffer;
        out.push({line:this.overflow?'[overlong reply]':line,action:!this.overflow&&/^[012]$/.test(line)?Number(line):null});
        this.buffer='';this.overflow=false;
      }else if(!this.overflow){if(this.buffer.length<64)this.buffer+=c;else this.overflow=true;}
    }
    return out;
  }
}
