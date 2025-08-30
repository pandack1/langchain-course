import os

from dotenv import load_dotenv
from langchain.prompts import PromptTemplate
from langchain_ollama import ChatOllama
from langchain_openai import ChatOpenAI

load_dotenv()


def main():
    print("Hello from langchain-course!")

    information = """Donald John Trump (born June 14, 1946) is an American politician, media personality, and businessman who is the 47th president of the United States. A member of the Republican Party, he served as the 45th president from 2017 to 2021.

    Born into a wealthy family in New York City, Trump graduated from the University of Pennsylvania in 1968 with a bachelor's degree in economics. He became the president of his family's real estate business in 1971, renamed it the Trump Organization, and began acquiring and building skyscrapers, hotels, casinos, and golf courses. He launched side ventures, many licensing the Trump name, and filed for six business bankruptcies in the 1990s and 2000s. From 2004 to 2015, he hosted the reality television show The Apprentice, bolstering his fame as a billionaire. Presenting himself as a political outsider, Trump won the 2016 presidential election against Democratic Party nominee Hillary Clinton.

    During his first presidency, Trump imposed a travel ban on seven Muslim-majority countries, expanded the Mexico–United States border wall, and enforced a family separation policy on the border. He rolled back environmental and business regulations, signed the Tax Cuts and Jobs Act, and appointed three Supreme Court justices. In foreign policy, Trump withdrew the U.S. from agreements on climate, trade, and Iran's nuclear program, and initiated a trade war with China. In response to the COVID-19 pandemic from 2020, he downplayed its severity, contradicted health officials, and signed the CARES Act. After losing the 2020 presidential election to Joe Biden, Trump attempted to overturn the result, culminating in the January 6 Capitol attack in 2021. He was impeached in 2019 for abuse of power and obstruction of Congress, and in 2021 for incitement of insurrection; the Senate acquitted him both times.

    In 2023, Trump was found liable in civil cases for sexual abuse and defamation and for business fraud. He was found guilty of falsifying business records in 2024, making him the first U.S. president convicted of a felony. After winning the 2024 presidential election against Kamala Harris, he was sentenced to a penalty-free discharge, and two felony indictments against him for retention of classified documents and obstruction of the 2020 election were dismissed without prejudice. A racketeering case related to the 2020 election in Georgia is pending.

    Trump began his second presidency by initiating mass layoffs of federal workers. He imposed tariffs on nearly all countries at the highest level since the Great Depression and signed the One Big Beautiful Bill Act. His administration's actions—including intimidation of political opponents and civil society, deportations of immigrants, and extensive use of executive orders—have drawn over 300 lawsuits challenging their legality. High-profile cases have underscored his broad interpretation of the unitary executive theory and have led to significant conflicts with the federal courts. Judges found many of his administration's actions to be illegal, and several have been described as unconstitutional.

    Since 2015, Trump's leadership style and political agenda—often referred to as Trumpism—have reshaped the Republican Party's identity. Many of his comments and actions have been characterized as racist or misogynistic, and he has made false or misleading statements and promoted conspiracy theories to an extent unprecedented in American politics. Trump's actions, especially in his second term, have been described as authoritarian and contributing to democratic backsliding. After his first term, scholars and historians ranked him as one of the worst presidents in American history.

    Early life and education
    A black-and-white photograph of Trump as a teenager, smiling, wearing a dark pseudo-military uniform with three ribbons and a white shoulder strap
    At New York Military Academy, 1964
    Donald John Trump was born on June 14, 1946, at Jamaica Hospital in the New York City borough of Queens, the fourth child of Fred Trump and Mary Anne MacLeod Trump.[1] He is of German and Scottish descent.[2] He grew up with his older siblings, Maryanne, Fred Jr., and Elizabeth, and his younger brother, Robert, in a house in the Jamaica Estates neighborhood of Queens.[3] Fred Trump paid his children each about $20,000 a year, equivalent to $265,000 a year in 2024. Trump was a millionaire in inflation-adjusted dollars by age eight.[4][a]

    Trump attended the private Kew-Forest School through seventh grade. He was a difficult child and showed an early interest in his father's business. His father enrolled him in New York Military Academy, a private boarding school, to complete secondary school.[5] The academy pushed students into sports[6] and taught the imperative of winning.[7] In high school his grades improved to a B average.[8] [b]

    Trump considered a show business career but instead, to be closer to home, enrolled at Fordham University in 1964.[10] He participated in the Reserve Officers' Training Corps program during his first year, attending classes in a military uniform every Wednesday, but dropped it in his second year.[11] He dropped football after three or four weeks and was a mediocre squash and tennis player.[12] His Fordham friends introduced him to golf.[13] His junior year he transferred to the Wharton School of the University of Pennsylvania, most often commuting to his father's office on weekends, and graduating in May 1968 with a Bachelor of Science in economics.[14][15] In college[16] he was not the top student he sometimes claimed to be.[17] By the time he went to Wharton—where he does not appear in a list of those receiving honors[c]—he was eyeing a career in real estate.[16] He was exempted from the draft during the Vietnam War due to a claim of bone spurs in his heels.[18] Notwithstanding five years in military school,[16] he had no interest in going to war.[18]

    Growing up, he considered his father and the family's pastor, Norman Vincent Peale,[19] to be his mentors.[20] His father told him repeatedly that he was "a king" and to be "a killer".[21] Peale preached self-confidence as the impetus for prosperity.
    """

    summary_template = """ given the information {information} about a person I want you to create:
        1. A short summary
        2. two interesting facts about them
        3. A question about them that would make someone curious to learn more
        4. A fun fact about them
        """
    summary_prompt_template = PromptTemplate(
        input_variables=["information"],
        template=summary_template,
    )

    # Using Ollama LLM
    llm = ChatOllama(model="gemma3:270m", temperature=0)

    # Using OpenAI LLM
    #llm = ChatOpenAI(model="gpt-3.5-turbo", temperature=0.7, max_tokens=500)
    chain = summary_prompt_template | llm

    response = chain.invoke(input={"information": information})
    print(response.content)


if __name__ == "__main__":
    main()
