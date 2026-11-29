// Used for Model 1 (MSE, raw output scores) and Model 2 (softmax output, cross-entropy): same layout.
// opts: { softmax: true for Model 2, accuracy: text for the info panel }
class Model_1{
	constructor(para, opts){
		this.opts = opts;
		this.hidden = para.L1.length;   // 20 for Model 1, 40 for Model 2
		this.params = [1, 2, 3].reduce((n, i) => n + para[`L${i}`].length * para[`L${i}`][0].length + para[`b${i}`].length, 0);
		this.alpha = opts.softmax ? 255 : 455;      // connection line strength
		this.outRange = opts.softmax ? 1 : 0.6;     // output value that gets the full output color
		this.Z1;
		this.A1;
		this.Z2;
		this.A2;
		this.Z3;

		this.L1 = math.matrix(para.L1);
		this.b1 = math.matrix(para.b1);

		this.L2 = math.matrix(para.L2);
		this.b2 = math.matrix(para.b2);

		this.L3 = math.matrix(para.L3);
		this.b3 = math.matrix(para.b3);

		this.L1_n = [];
		this.L2_n = [];
		this.L3_n = [];

	  	this.dot_pos = 6;
		this.dot_num = 3;

	  let y1 = 200, y2 = 200, y3 = 180;
	  for (let i = 0; i < 15; i++) {this.L1_n.push([610,  y1]);y1 += 40;}

	  for (let i = 0; i < 15; i++) {this.L2_n.push([980,  y2]);y2 += 40;}

	  for (let i = 0; i < 10; i++) { this.L3_n.push([1200, y3]); y3 += 65;}

	}

	// Forward pass only (no drawing). X1: 784x1 math.js matrix. Returns the output layer.
	forward(X1){

		this.xs = math.flatten(X1).toArray();
		this.notEmpty = !this.xs.every(x => x === 0);

		this.Z1 = math.add(
		  math.multiply(this.L1, X1),
		  this.b1
		  );
		this.A1 = math.map(this.Z1, x => Math.max(0, x));
		this.A1_data = this.A1.toArray();


		this.Z2 = math.add(
		  math.multiply(this.L2, this.A1),
		  this.b2
		  );
		this.Z2_data = this.Z2.toArray();
		this.A2 = math.map(this.Z2, x => Math.max(0, x));
		this.A2_data = this.A2.toArray();

		this.Z3 = math.add(
		  math.multiply(this.L3, this.A2),
		  this.b3
		  );

		this.Z3_data = this.Z3.toArray();
		this.out = this.opts.softmax ? softmax(this.Z3) : this.Z3;
		this.out_data = this.out.toArray();

		this.predictions = this.Z3_data.map(row => row[0]);

		this.highestIndex = this.predictions.indexOf(Math.max(...this.predictions));
		return math.flatten(this.out).toArray();
	}

	draw(X1,cell_pos,show_lines,show_labels){
		if (X1 !== this._lastX) {   // the board returns a new matrix only when the drawing changes
			this.forward(X1);
			this._lastX = X1;
		}
		const boardMatrix_not_empty = this.notEmpty;

		push();

		if(show_labels){
			noFill();
			stroke("#D3DAD9");
			strokeWeight(2);
			rect(500,100,600,750,20,0,20,0);
		}
		

		stroke(255);
  		strokeWeight(0.1);

		push();

		fill("#09154050");
		rect(560,150,100,640,20,20,20,20);
		pop();

		push();
		fill("#21183250");
		rect(930,150,100,640,20,20,20,20);
		pop();

		pop();

		if(boardMatrix_not_empty && show_lines){
			push();
			for(let j=0;j<this.L1_n.length;j++){
				for(let i=0;i<783;i += 15){
				  stroke(203, 241, 245,this.xs[i]*this.alpha);
				  strokeWeight(0.6);
				  line(cell_pos[i].x,cell_pos[i].y,this.L1_n[j][0],this.L1_n[j][1]);
				}
			}
			pop();

			push();
			for(let i=0;i<this.L2_n.length;i++){
			  for(let j=0;j<this.L1_n.length;j++){
			    let c2 = map(this.A2_data[i][0],0,0.8,0,1);
			    stroke(255, 209, 209,c2*this.alpha);
			    strokeWeight(1);
			    line(this.L1_n[j][0],this.L1_n[j][1],this.L2_n[i][0],this.L2_n[i][1]);
			  }
			}
			pop();

			push();
			for(let i=0;i<this.L2_n.length;i++){
			  for(let j=0;j<this.L3_n.length;j++){
			    let c3 = map(this.out_data[j][0],0,0.8,0,1);
			    stroke(226, 62, 87,c3*this.alpha);
			    strokeWeight(1);
			    line(this.L3_n[j][0],this.L3_n[j][1],this.L2_n[i][0],this.L2_n[i][1]);
			  }
			}
			pop();
		}






		push();
		push();
		for(let i=0;i<this.L1_n.length;i++){
			if((i>=this.dot_pos) && i<=(this.dot_pos+this.dot_num-1)){
				stroke(100,100,255);
				strokeWeight(1);
				fill(0);
				circle(this.L1_n[i][0],this.L1_n[i][1],10)
			}else{
				rectMode(CENTER,CENTER);
				let c1 = map(this.A1_data[i],0,3,0,1,true);
				stroke(100,100,255);
				strokeWeight(1);
				fill(c1*100,c1*100,c1*255);
				rect(this.L1_n[i][0],this.L1_n[i][1],40,30,20,0,20,0);

				push();
				textSize(10);
				textAlign(CENTER, CENTER);
				fill(255);
				text(this.A1_data[i][0].toFixed(3),this.L1_n[i][0],this.L1_n[i][1]);
				pop();
			}
		}
		pop();

		push();
		for(let i=0;i<this.L2_n.length;i++){
		  	if((i>=this.dot_pos) && i<=(this.dot_pos+this.dot_num-1)){
				stroke(255,209,209);
				strokeWeight(1);
				fill(0);
				circle(this.L2_n[i][0],this.L2_n[i][1],10)
			}else{
				rectMode(CENTER,CENTER);
				let colo = map(this.A2_data[i][0],0,5,0,0.6,true);
				stroke(255,209,209);
				strokeWeight(1);
				fill(colo*255,colo*209,colo*209);
				rect(this.L2_n[i][0],this.L2_n[i][1],40,30,0,20,0,20);

				push();
				textSize(10);
				textAlign(CENTER, CENTER);
				fill(255);
				text(this.A2_data[i][0].toFixed(3),this.L2_n[i][0],this.L2_n[i][1]);
				pop();
			}
		}
		pop();

		push();
		for(let i=0;i<this.L3_n.length;i++){
		  rectMode(CENTER,CENTER);
		  let colo = map(this.out_data[i][0],0,this.outRange,0,1,true);
		  stroke(255,62,87);
		  strokeWeight(1);
		  fill(colo*255,colo*62,colo*87);
		  rect(this.L3_n[i][0],this.L3_n[i][1],60,30,0,20,20,20);

		  push();
		  textSize(15);
		  textAlign(CENTER, CENTER);
		  fill(255);
		  text(this.out_data[i][0].toFixed(3),this.L3_n[i][0],this.L3_n[i][1]);
		  pop();
		}
		pop();

		pop();


		push()
		rectMode(CENTER,CENTER);
  		fill("#21212190");
  		stroke(255);
  		strokeWeight(0.1);
  		rect(1420,445,100,100,20,0,20,20);
  		if(boardMatrix_not_empty){
		    fill("#D3DAD9");
		    textSize(100);
		    //stroke(252, 173, 56);
  			//strokeWeight(5);
  			noStroke();
		    textAlign(CENTER, CENTER);
		    text(this.highestIndex,1420,430);
		}
	    pop();

	    if(show_labels){
	    	push();
		    textSize(20);
		    fill("#D3DAD9");
			textAlign(CENTER, CENTER);
			text("Hidden Layers",(2*500+600)/2,120);
		    pop();

		    push();
		    textSize(15);
		    fill("#D3DAD9");
			textAlign(CENTER, CENTER);
			text(`1st Hidden Layer \n ${this.hidden} Neurons`,(2*560+100)/2,820);
		    pop();

		    push();
		    textSize(15);
		    fill("#D3DAD9");
			textAlign(CENTER, CENTER);
			text(`2nd Hidden Layer \n ${this.hidden} Neurons`,(2*930+100)/2,820);
		    pop();

		    push();
		    textSize(20);
		    fill("#D3DAD9");
			textAlign(CENTER, CENTER);
			text("Output Layer",1200,800);
		    pop();

		    push();
		    textSize(20);
		    fill("#D3DAD9");
			textAlign(CENTER, CENTER);
			text("Prediction",1420,540);
		    pop();

		    push();
			fill("#D3DAD9");
			let info = "Trained using JAX (Python)\n" +
			             `Parameters: ${this.params.toLocaleString("en-US")}\n` +
			             `Test Accuracy: ${this.opts.accuracy}\n` +
			             "Steps: 40,000 (batch 256)\n" +
			             `Loss Function: ${this.opts.softmax ? "Cross-Entropy" : "MSE"}\n` +
			             "Optimizer: Mini-Batch Adam.";

			textSize(15); textAlign(CENTER, CENTER); fill(255); textLeading(25);
			text(info, 260, 690);
			pop();
	    }

	}


}