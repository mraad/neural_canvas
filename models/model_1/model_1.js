// Used for Model 1 (MSE, raw output scores) and Model 2 (softmax output, cross-entropy): same layout.
// opts: { softmax: true for Model 2, accuracy: text for the info panel }
class Model_1{
	constructor(para, opts){
		this.opts = opts;
		this.hidden = para.L1.length;   // 20 for Model 1, 40 for Model 2
		this.params = [1, 2, 3].reduce((n, i) => n + para[`L${i}`].length * para[`L${i}`][0].length + para[`b${i}`].length, 0);
		this.alpha = opts.softmax ? 255 : 455;      // connection line strength
		this.outRange = opts.softmax ? 1 : 0.6;     // output value that gets the full output color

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
			drawInputLines(cell_pos, this.xs, this.L1_n, this.alpha);

			drawLinks(this.L1_n, this.L2_n, this.A2_data, [255, 209, 209], this.alpha);

			drawLinks(this.L2_n, this.L3_n, this.out_data, [226, 62, 87], this.alpha);
		}






		push();
		drawColumn(this.L1_n, this.A1_data, { rgb: [100, 100, 255], range: 3, radii: [20, 0, 20, 0], dots: [this.dot_pos, this.dot_num] });

		drawColumn(this.L2_n, this.A2_data, { rgb: [255, 209, 209], range: 5, cap: 0.6, radii: [0, 20, 0, 20], dots: [this.dot_pos, this.dot_num] });

		drawColumn(this.L3_n, this.out_data, { rgb: [255, 62, 87], range: this.outRange, w: 60, radii: [0, 20, 20, 20], size: 15 });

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
  			noStroke();
		    textAlign(CENTER, CENTER);
		    text(this.highestIndex,1420,430);
		}
	    pop();

	    if(show_labels){
	    	label("Hidden Layers",(2*500+600)/2,120, 20);
		    label(`1st Hidden Layer \n ${this.hidden} Neurons`,(2*560+100)/2,820);
		    label(`2nd Hidden Layer \n ${this.hidden} Neurons`,(2*930+100)/2,820);
		    label("Output Layer",1200,800, 20);
		    label("Prediction",1420,540, 20);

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