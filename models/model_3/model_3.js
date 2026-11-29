// Used for Model 3 (Eastern Arabic-Indic digits) and Model 4 (Persian digits): same layout, different weights and labels.
// opts: { digits: 10-char string of output glyphs, font, title, accuracy }
class Model_3{
	constructor(para, opts){
		this.opts = opts;

		this.L1 = math.matrix(para.L1);
		this.b1 = math.matrix(para.b1);

		this.L2 = math.matrix(para.L2);
		this.b2 = math.matrix(para.b2);

		this.L3 = math.matrix(para.L3);
		this.b3 = math.matrix(para.b3);

		this.L4 = math.matrix(para.L4);
		this.b4 = math.matrix(para.b4);

		this.L1_n = [];
		this.L2_n = [];
		this.L3_n = [];
		this.L4_n = [];

		this.dot_pos = 6;
		this.dot_num = 3;

	  let y1 = 200, y2 = 200, y3 = 200,y4 = 270;
	  for (let i = 0; i < 15; i++) { this.L1_n.push([575,  y1]); y1 += 40; }
	  for (let i = 0; i < 15; i++) { this.L2_n.push([835,  y2]); y2 += 40; }
	  for (let i = 0; i < 15; i++) { this.L3_n.push([1090, y3]); y3 += 40; }
	  for (let i = 0; i < 10; i++) { this.L4_n.push([1290, y4]); y4 += 40; }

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


		this.A3 = math.map(this.Z3, x => Math.max(0, x));
		this.A3_data = this.A3.toArray();

		this.Z4 = math.add(
		  math.multiply(this.L4, this.A3),
		  this.b4
		  );

		this.Z4_data = this.Z4.toArray();

		this.A4 = softmax(this.Z4);
		this.A4_data = this.A4.toArray();

		this.predictions = this.Z4_data.map(row => row[0]);

		this.highestIndex = this.predictions.indexOf(Math.max(...this.predictions));
		return math.flatten(this.A4).toArray();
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
			rect(480,100,690,750,20,0,20,0);
		}
		

		stroke(255);
  		strokeWeight(0.1);

		push();
		fill("#09154050");
		rect(540,150,70,640,20,20,20,20);
		pop();

		push();
		fill("#21183250");
		rect(800,150,70,640,20,20,20,20);
		pop();

		push();
		fill("#3D000050");
		rect(1055,150,70,640,20,20,20,20);
		pop();

		pop();


		if(boardMatrix_not_empty && show_lines){
			drawInputLines(cell_pos, this.xs, this.L1_n, 455);

			drawLinks(this.L1_n, this.L2_n, this.A2_data, [255, 209, 209]);

			drawLinks(this.L2_n, this.L3_n, this.A3_data, [226, 62, 87]);

			drawLinks(this.L3_n, this.L4_n, this.A4_data, [255, 45, 241]);
		}






		push();
		drawColumn(this.L1_n, this.A1_data, { rgb: [100, 100, 255], range: 3, radii: [20, 0, 20, 0], dots: [this.dot_pos, this.dot_num] });

		drawColumn(this.L2_n, this.A2_data, { rgb: [255, 209, 209], range: 8, cap: 0.6, radii: [0, 20, 0, 20], dots: [this.dot_pos, this.dot_num] });

		drawColumn(this.L3_n, this.A3_data, { rgb: [255, 62, 87], range: 20, radii: [0, 20, 20, 20], dots: [this.dot_pos, this.dot_num] });

		drawColumn(this.L4_n, this.A4_data, { rgb: [76, 35, 101], range: 1, radii: [5, 20, 0, 20] });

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
		    textFont(this.opts.font);
		    text(this.opts.digits[this.highestIndex],1420,420);
		}
	    pop();

	    if(show_labels){
	    	label("Hidden Layers",(2*480+690)/2,120, 20);
		    label("1st Hidden Layer \n 20 Neurons",(2*540+70)/2,820);
		    label("2nd Hidden Layer \n 20 Neurons",(2*800+70)/2,820);
		    label("3rd Hidden Layer \n 15 Neurons",(2*1055+70)/2,820);
		    label("Output Layer",1290,670);
		    label("Prediction",1420,540, 20);

		    push();
			fill("#D3DAD9");
			let info = "Trained using JAX (Python)\n" +
			             "Parameters: 16,595\n" +
			             `Test Accuracy: ${this.opts.accuracy}\n` +
			             "Steps: 40,000 (batch 256)\n" +
			             "Loss Function: Cross-Entropy\n" +
			             "Optimizer: Mini-Batch Adam.";

			textSize(15); textAlign(CENTER, CENTER); fill(255); textLeading(25);
			text(info, 260, 690);
			pop();

			push();
			fill("#D3DAD9");
			textSize(20); textAlign(CENTER, CENTER); fill(255); textLeading(25);
			text(this.opts.title, 270, 180);
			pop();
	    }

	}




}