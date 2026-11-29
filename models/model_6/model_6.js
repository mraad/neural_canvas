class Model_6 {
    constructor(para) {
        this.K1 = math.matrix(para.K1);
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

		this.dot_pos = 6;
		this.dot_num = 3;

		let y1 = 200, y2 = 200, y3 = 180;
		for (let i = 0; i < 15; i++) {this.L1_n.push([900,  y1]);y1 += 40;}

		for (let i = 0; i < 15; i++) {this.L2_n.push([1050,  y2]);y2 += 40;}

		for (let i = 0; i < 10; i++) { this.L3_n.push([1200, y3]); y3 += 65;}

        this.featureBoards = [];  // conv output, before ReLU   (26x26)
		this.reluBoards = [];     // after ReLU                 (26x26)
		this.poolBoards = [];     // after max pooling          (13x13)

		let Y = 160;
		for (let i = 0; i < 8; i++) {
		    this.featureBoards.push(new MatrixBoard({ x: 460, y: Y, rows: 26, cols: 26, cellSize: 3 }));
		    this.reluBoards.push(new MatrixBoard({ x: 560, y: Y, rows: 26, cols: 26, cellSize: 3 }));
		    this.poolBoards.push(new MatrixBoard({ x: 730, y: Y+20, rows: 13, cols: 13, cellSize: 3 }));
		    Y += 80;
		}
    }

    // Forward pass only (no drawing). X1: 784x1 math.js matrix. Returns the 10 output probabilities.
    forward(X1) {
        const x = math.reshape(math.flatten(X1), [28, 28]).toArray();
        this.empty = x.every(row => row.every(v => v === 0));

        // Conv block: (28,28) -> (26,26,8) -> (13,13,8)
        this.Z1 = conv2d(x, this.K1, this.b1);
        this.C1 = math.map(this.Z1, v => Math.max(0, v));
        this.A1 = maxPool(this.C1);

        // Dense block
        this.Z2 = math.add(math.multiply(this.L2, flattenHWC(this.A1)), this.b2);
        this.A2 = math.map(this.Z2, v => Math.max(0, v));
        this.A2_data = this.A2.toArray();

        this.Z3 = math.add(math.multiply(this.L3, this.A2), this.b3);
        this.A3 = math.map(this.Z3, v => Math.max(0, v));
        this.A3_data = this.A3.toArray();

        this.Z4 = math.add(math.multiply(this.L4, this.A3), this.b4);
        this.A4 = softmax(math.flatten(this.Z4));
        this.A4_data = this.A4.toArray();
        return this.A4_data;
    }

    // Copy the feature maps of the last forward pass into the boards.
    updateMaps() {
        for (let i = 0; i < 8; i++) {
            if (this.empty) {
                this.featureBoards[i].clear();
                this.reluBoards[i].clear();
                this.poolBoards[i].clear();
            } else {
                this.featureBoards[i].setMatrix(featureMap(this.Z1, i, true));
                this.reluBoards[i].setMatrix(featureMap(this.C1, i));
                this.poolBoards[i].setMatrix(featureMap(this.A1, i));
            }
        }
    }

    draw(X1, cell_pos, show_lines, show_labels) {
        if (X1 !== this._lastX) {   // the board returns a new matrix only when the drawing changes
            this.forward(X1);
            this.updateMaps();
            this._lastX = X1;
        }
        const empty = this.empty;

        for (let i = 0; i < 8; i++) {
            this.featureBoards[i].draw();
            this.reluBoards[i].draw();
            this.poolBoards[i].draw();
        }

		push();
		if(show_labels){
			noFill();
			stroke("#D3DAD9");
			strokeWeight(2);
			rect(850,145,260,700,20,0,20,0);
			rect(450,145,200,700,0,20,0,20);
			rect(720,175,60,610,0,20,20,20);
		}

		
		stroke(255);
  		strokeWeight(0.1);

		push();
		fill("#09154050");
		rect(this.L1_n[0][0]-70/2,150,70,640,20,20,20,20);
		pop();

		push();
		fill("#21183250");
		rect(this.L2_n[0][0]-70/2,150,70,640,20,20,20,20);
		pop();

		pop();
		if(!empty && show_lines){
			drawLinks(this.L1_n, this.L2_n, this.A3_data, [255, 209, 209]);

			drawLinks(this.L2_n, this.L3_n, this.A4_data, [226, 62, 87]);
		}

		push();


		drawColumn(this.L1_n, this.A2_data, { rgb: [100, 100, 255], range: 12, radii: [20, 0, 20, 0], dots: [this.dot_pos, this.dot_num] });

		drawColumn(this.L2_n, this.A3_data, { rgb: [255, 209, 209], range: 18, cap: 0.6, radii: [0, 20, 0, 20], dots: [this.dot_pos, this.dot_num] });

		drawColumn(this.L3_n, this.A4_data, { rgb: [255, 62, 87], range: 1, w: 60, radii: [0, 20, 20, 20], size: 15 });

		pop();


		push()
		rectMode(CENTER,CENTER);
  		fill("#21212190");
  		stroke(255);
  		strokeWeight(0.1);
  		rect(1420,445,100,100,20,0,20,20);
  		if(!empty){
		    fill("#D3DAD9");
		    textSize(100);
  			noStroke();
		    textAlign(CENTER, CENTER);
		    text(this.predict(),1420,430);
		}
	    pop();

	    if(show_labels){
			label("Fully Connected Layer",(2*850+260)/2,130);
		    label("Convolutional Layer",(2*450+200)/2,130);
		    label("Pooling Layer",(2*720+60)/2,160);
		    label("40 Neurons",(2*this.L1_n[0][0])/2,820);
		    label("40 Neurons",(2*this.L2_n[0][0])/2,820);
		    label("Before\nReLU",(2*460+75)/2,820);
		    label("After\nReLU",(2*560+75)/2,820);
		    label("Prediction",1420,540, 20);

		    push();
			let info = "Trained using JAX (Python)\n" +
			             "Parameters: 56,250\n" +
			             "Test Accuracy: 99%\n" +
			             "Steps: 40,000 (batch 256)\n" +
			             "Loss Function: Cross-Entropy\n" +
			             "Optimizer: Mini-Batch Adam.";

			textSize(15); textAlign(CENTER, CENTER); fill(255); textLeading(25);
			text(info, 260, 690);
			pop();

			push();
			textSize(20); textAlign(CENTER, CENTER); fill("#D3DAD9"); textLeading(18);
			text("CNN on MNIST", 270, 180);
			pop();
		}

        
    }

    predict() {
        return this.A4_data.indexOf(Math.max(...this.A4_data));
    }
}
