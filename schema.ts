export interface Answer {
	text: string;
	answer_start: number;
}

export interface Qa {
	question: string;
	id: string;
	answers: Answer[];
	is_impossible: boolean;
}

export interface Paragraph {
	qas: Qa[];
	context: string;
}

export interface Data {
	title: string;
	paragraphs: Paragraph[];
}

export interface RootObject {
	version: string;
	data: Data[];
}
