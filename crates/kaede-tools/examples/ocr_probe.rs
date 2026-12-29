fn main() {
    let dir = kaede_tools::ocr::warm_up().expect("warm_up");
    println!("modelos en {}", dir.display());
    let img = std::env::args().nth(1).expect("png");
    let words = kaede_tools::ocr::words_in_png(std::path::Path::new(&img), (0,0)).expect("ocr");
    println!("palabras: {}", words.len());
    for w in words.iter() {
        println!("  {:?} @ {},{} {}x{}", w.text, w.x, w.y, w.w, w.h);
    }
}
