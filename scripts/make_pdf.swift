import Foundation
import CoreGraphics
import CoreText
import AppKit

let args = CommandLine.arguments
guard args.count == 3 else {
    fputs("Usage: swift make_pdf.swift input.txt output.pdf\n", stderr)
    exit(2)
}

let inputPath = args[1]
let outputPath = args[2]
let rawText = try String(contentsOfFile: inputPath, encoding: .utf8)

func font(_ name: String, _ size: CGFloat) -> CTFont {
    return CTFontCreateWithName(name as CFString, size, nil)
}

let bodyFont = font("PingFangSC-Regular", 11.5)
let boldFont = font("PingFangSC-Semibold", 12.2)
let titleFont = font("PingFangSC-Semibold", 22.0)
let subtitleFont = font("PingFangSC-Regular", 11.2)
let sectionFont = font("PingFangSC-Semibold", 15.0)
let monoFont = font("Menlo-Regular", 9.8)

let bodyStyle = NSMutableParagraphStyle()
bodyStyle.lineSpacing = 4
bodyStyle.paragraphSpacing = 4

let headingStyle = NSMutableParagraphStyle()
headingStyle.lineSpacing = 4
headingStyle.paragraphSpacingBefore = 8
headingStyle.paragraphSpacing = 6

let titleStyle = NSMutableParagraphStyle()
titleStyle.lineSpacing = 5
titleStyle.paragraphSpacing = 8

func attrs(font: CTFont, color: NSColor = NSColor(calibratedRed: 0.09, green: 0.13, blue: 0.18, alpha: 1), style: NSParagraphStyle) -> [NSAttributedString.Key: Any] {
    return [
        .font: font,
        .foregroundColor: color,
        .paragraphStyle: style
    ]
}

let attributed = NSMutableAttributedString()
let lines = rawText.components(separatedBy: "\n")
for (index, line) in lines.enumerated() {
    let text = line + (index == lines.count - 1 ? "" : "\n")
    let trimmed = line.trimmingCharacters(in: .whitespaces)
    let attributes: [NSAttributedString.Key: Any]

    if index == 0 {
        attributes = attrs(font: titleFont, color: NSColor(calibratedRed: 0.07, green: 0.20, blue: 0.29, alpha: 1), style: titleStyle)
    } else if index == 1 || index == 2 {
        attributes = attrs(font: subtitleFont, color: NSColor(calibratedRed: 0.32, green: 0.39, blue: 0.46, alpha: 1), style: bodyStyle)
    } else if trimmed.hasPrefix("一、") || trimmed.hasPrefix("二、") || trimmed.hasPrefix("三、") || trimmed.hasPrefix("四、") || trimmed.hasPrefix("五、") {
        attributes = attrs(font: sectionFont, color: NSColor(calibratedRed: 0.07, green: 0.20, blue: 0.29, alpha: 1), style: headingStyle)
    } else if trimmed.hasPrefix("第 ") || trimmed.hasPrefix("时间：") || trimmed.hasPrefix("目标：") || trimmed.hasPrefix("交付：") || trimmed.hasPrefix("关键问题：") || trimmed.hasPrefix("注意：") || trimmed.hasPrefix("重点：") || trimmed.hasPrefix("核心论点：") || trimmed.hasPrefix("论文主线：") || trimmed.hasPrefix("阶段结束要能回答：") || trimmed.hasPrefix("每日重点：") || trimmed.hasPrefix("优先实现的评价指标：") {
        attributes = attrs(font: boldFont, color: NSColor(calibratedRed: 0.12, green: 0.25, blue: 0.35, alpha: 1), style: bodyStyle)
    } else if trimmed.contains("v0.") || trimmed.contains("v1.") || trimmed.contains("APAG") || trimmed.contains("baseline") || trimmed.contains("schema") || trimmed.contains("Prompting") {
        attributes = attrs(font: bodyFont, color: NSColor(calibratedRed: 0.10, green: 0.14, blue: 0.18, alpha: 1), style: bodyStyle)
    } else if trimmed.hasPrefix("- ") {
        attributes = attrs(font: bodyFont, color: NSColor(calibratedRed: 0.10, green: 0.14, blue: 0.18, alpha: 1), style: bodyStyle)
    } else {
        attributes = attrs(font: bodyFont, style: bodyStyle)
    }
    attributed.append(NSAttributedString(string: text, attributes: attributes))
}

let pageWidth: CGFloat = 595.28
let pageHeight: CGFloat = 841.89
let marginX: CGFloat = 54
let marginTop: CGFloat = 54
let marginBottom: CGFloat = 58
let textRect = CGRect(x: marginX, y: marginBottom, width: pageWidth - marginX * 2, height: pageHeight - marginTop - marginBottom)

var mediaBox = CGRect(x: 0, y: 0, width: pageWidth, height: pageHeight)
guard let pdfContext = CGContext(URL(fileURLWithPath: outputPath) as CFURL, mediaBox: &mediaBox, nil) else {
    fputs("Failed to create PDF context\n", stderr)
    exit(1)
}

let framesetter = CTFramesetterCreateWithAttributedString(attributed as CFAttributedString)
var currentRange = CFRange(location: 0, length: 0)
let totalLength = attributed.length
var pageNumber = 1

while currentRange.location < totalLength {
    pdfContext.beginPDFPage(nil)

    pdfContext.saveGState()
    pdfContext.setFillColor(CGColor(red: 1, green: 1, blue: 1, alpha: 1))
    pdfContext.fill(mediaBox)
    pdfContext.restoreGState()

    let path = CGMutablePath()
    path.addRect(textRect)
    let frame = CTFramesetterCreateFrame(framesetter, currentRange, path, nil)
    CTFrameDraw(frame, pdfContext)

    let footer = NSAttributedString(
        string: "\(pageNumber)",
        attributes: attrs(font: font("PingFangSC-Regular", 9), color: NSColor(calibratedRed: 0.45, green: 0.50, blue: 0.56, alpha: 1), style: bodyStyle)
    )
    let footerLine = CTLineCreateWithAttributedString(footer)
    pdfContext.textPosition = CGPoint(x: pageWidth / 2 - 4, y: 28)
    CTLineDraw(footerLine, pdfContext)

    let visibleRange = CTFrameGetVisibleStringRange(frame)
    if visibleRange.length == 0 {
        break
    }
    currentRange.location += visibleRange.length
    currentRange.length = 0
    pageNumber += 1

    pdfContext.endPDFPage()
}

pdfContext.closePDF()
